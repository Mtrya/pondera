"""Offline trace production: configuration, engine execution, shards, and checks.

The public entry point is ``run_pipeline``. It reads a prepared root pool,
then runs engine -> sidecar decoding -> synthesis for each root, checkpointing
every collected root beside the release so interrupted runs recollect only
missing roots, and publishes complete shards atomically. Exhaustive replay is
an explicit diagnostic, outside normal production.
"""

import fcntl
import gc
import hashlib
import json
import math
import os
import pickle
import random
import re
import shutil
import signal
import time
from collections import Counter, deque
from concurrent.futures import (
    FIRST_COMPLETED,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
)
from contextlib import ExitStack, contextmanager
from multiprocessing import get_context
from multiprocessing.util import Finalize
from pathlib import Path
from uuid import uuid4

import numpy as np

from pondera.chess import _rules as rules
from pondera.chess.codec import value_bin
from pondera.chess.vocabulary import (
    CHESS_TOKENIZER_VERSION,
    MATE_LOSS,
    MATE_WIN,
    PAD,
    VALUE,
)
from pondera.data.config import (
    FAITHFUL_MODES,
    PRESENTATION_NAMES,
    parse_recipe,
    parse_traversal_modes,
)
from pondera.data.dataset import (
    DATA_FORMAT_VERSION,
    READABLE_DATA_FORMATS,
    load_manifest,
    load_trace_arrays,
    read_release,
    read_root_rows,
    row_presentation,
    validate_trace_arrays,
    write_manifest,
    write_trace_rows,
)
from pondera.data.progress import ReleaseProgress
from pondera.data.roots.pool import RootPool, pool_path, read_roots
from pondera.data.trace import (
    CLAIM_DRAW_UCI,
    READABLE_GRAMMAR_VERSIONS,
    SIDECAR_SCHEMA,
    SIDECAR_SCHEMA_WIDE,
    TRACE_GRAMMAR_VERSION,
    _synthesize_validated_root,
    decode_sidecar,
    parse_sidecar,
    replay,
    sample_traversal_mode,
    validate_root,
)
from pondera.uci_process import UciProcess


def sample_distribution(rng, distribution):
    roll = rng.random()
    cumulative = 0.0
    fallback = distribution[0][0]
    for key, probability in distribution:
        if probability > 0.0:
            fallback = key
        cumulative += probability
        if roll < cumulative:
            return key
    return fallback


def sample_search(sampling, seed, root_id):
    return sample_distribution(
        random.Random(f"{seed}:{root_id}:search"), sampling.joint
    )


def sample_presentation(sampling, seed, root_id):
    return sample_distribution(
        random.Random(f"{seed}:{root_id}:presentation"), sampling.presentations
    )


class CollectionError(RuntimeError):
    """A pipeline input or result that violates the production contract."""


class EngineTimeoutError(CollectionError):
    """The engine exceeded the per-root deadline; the root is dropped."""


class EngineStartupError(CollectionError):
    """The worker cannot start an engine; no root attempt was made."""


# A root that keeps failing stops being retried but is never dropped silently:
# its shard stays unpublished and the run fails loudly once everything else
# is done. The run-level bound stops a systemic failure (e.g. a full disk)
# from burning one retry budget on every remaining root.
MAX_ROOT_ATTEMPTS = 3
MAX_RUN_FAILURES = 64


def _root_teacher(root):
    width = root["teacher_width"]
    depth = root["depth"]
    if not isinstance(width, int) or isinstance(width, bool) or width < 1:
        raise CollectionError(f"Root {root['root_id']} has an invalid teacher width")
    if not isinstance(depth, int) or isinstance(depth, bool) or depth < 1:
        raise CollectionError(f"Root {root['root_id']} has an invalid depth")
    return width, depth


def _engine_path(engine):
    path = Path(engine)
    if path.is_file():
        return path.resolve()
    resolved = shutil.which(engine)
    if resolved is None:
        raise FileNotFoundError(engine)
    return Path(resolved).resolve()


def _start_engine(engine_path, config):
    """Start an engine, separating worker failures from root failures."""
    try:
        return _Engine(
            engine_path,
            config.search.hash_mb,
            config.search.timeout_seconds,
            config.search.syzygy_path,
            config.search.syzygy_probe_limit,
        )
    except (CollectionError, OSError) as error:
        raise EngineStartupError(f"engine failed to start: {error}") from error


def _check_sidecar(
    root, sidecar, config, engine_name, teacher=None, *, check_session=True
):
    width, depth = _root_teacher(root)
    repetition = validate_root(root, sidecar)
    if sidecar.search_start["depth"] != depth:
        raise CollectionError(f"Requested depth differs for root {root['root_id']}")
    if sidecar.search_end["depth"] != depth:
        raise CollectionError(f"Search did not complete for root {root['root_id']}")
    if sidecar.configured_width != width:
        raise CollectionError(f"Teacher width differs for root {root['root_id']}")
    if check_session:
        if sidecar.engine != engine_name:
            raise CollectionError(f"Engine name differs for root {root['root_id']}")
        if teacher is not None and (
            sidecar.value_mate != teacher[0] or sidecar.max_ply != teacher[1]
        ):
            raise CollectionError(
                f"Teacher constants differ for root {root['root_id']}"
            )
        if sidecar.session["options"]["threads"] != 1:
            raise CollectionError(f"Thread count differs for root {root['root_id']}")
        if sidecar.session["options"]["hash_mb"] != config.search.hash_mb:
            raise CollectionError(f"Hash size differs for root {root['root_id']}")
    return repetition


class _Engine(UciProcess):
    """One worker's UCI process, reset to fresh search state for each root."""

    error_type = CollectionError
    timeout_type = EngineTimeoutError

    def __init__(
        self, path, hash_mb, timeout=3600, syzygy_path=None, syzygy_probe_limit=7
    ):
        if syzygy_path is not None and (
            not Path(syzygy_path).is_dir() or not any(Path(syzygy_path).glob("*.rtbw"))
        ):
            # Probing must fail loudly here; an unusable directory would
            # silently produce ordinary searches under a probing identity.
            raise CollectionError(f"Syzygy tablebases are unusable: {syzygy_path}")
        super().__init__(path, timeout)
        try:
            deadline = time.monotonic() + timeout
            self._send("uci")
            _, banner = self._read_until("uciok", deadline)
            if not any(line.startswith("option name TraceLog ") for line in banner):
                raise CollectionError(f"Engine does not expose TraceLog: {path}")
            self._send("setoption name Threads value 1")
            self._send(f"setoption name Hash value {hash_mb}")
            if syzygy_path is not None:
                self._send(f"setoption name SyzygyPath value {syzygy_path}")
                self._send(
                    f"setoption name SyzygyProbeLimit value {syzygy_probe_limit}"
                )
        except BaseException:
            self.close(force=True)
            raise

    session_checked = False

    def search(self, fen, trace_path, width, depth):
        deadline = time.monotonic() + self.timeout
        self._send("setoption name TraceLog value ")
        # Stockfish 17.1 clears the TT, search histories and NNUE refresh cache.
        self._send("ucinewgame")
        self._send(f"setoption name MultiPV value {width}")
        self._send(f"setoption name TraceLog value {trace_path}")
        self._send("isready")
        self._read_until("readyok", deadline)
        self._send(f"position fen {fen}")
        self._send(f"go depth {depth}")
        bestmove, _ = self._read_until("bestmove", deadline)
        parts = bestmove.split()
        if len(parts) < 2:
            raise CollectionError(f"engine returned no bestmove: {bestmove!r}")
        return parts[1]


ROOT_ROW_FIELDS = ("split", "fen", "repetition", "turn", "source")


def _write_shard(directory, records, presentations, dropped):
    rows = []
    for synthesized in records:
        root = synthesized.root
        for presentation in presentations[root["root_id"]]:
            row = synthesized.rows[presentation]
            rows.append(
                {
                    **{name: root[name] for name in ROOT_ROW_FIELDS if name in root},
                    "root_id": root["root_id"],
                    "synthesis": row.synthesis,
                    "teacher_width": synthesized.teacher_width,
                    "teacher_depth": synthesized.depth,
                    "trace_text": row.trace_text,
                    "final_value": synthesized.final_value,
                    "trace_atom_count": len(row.tokens),
                    "final_move": row.final_move,
                    "mate_distance": row.mate_distance,
                    "trace_atom_ids": row.tokens,
                }
            )
    write_trace_rows(directory, rows)
    payload = {"rows": len(rows), "dropped": dropped}
    write_manifest(directory / "manifest.json", payload)
    return payload


def _recover_shard(output, index, group):
    final = output / f"shard-{index:06d}"
    manifest = load_manifest(final / "manifest.json")
    if not isinstance(manifest.get("rows"), int):
        raise FileExistsError(f"Unregistered shard has no valid row count: {final}")
    dropped = manifest["dropped"]
    drop_ids = set(dropped)
    if len(drop_ids) != len(dropped) or not drop_ids <= {
        root["root_id"] for root in group
    }:
        raise ValueError(f"Unregistered shard has different dropped roots: {final}")
    roots = [root for root in group if root["root_id"] not in drop_ids]
    published = {"path": final.name, "rows": manifest["rows"]}
    _, rows = _read_shard_metadata(output, published)
    if [(row["root_id"], row_presentation(row)) for row in rows] != [
        (root["root_id"], root["presentation"]) for root in roots
    ]:
        raise ValueError(f"Shard has different roots: {final}")
    expected = {root["root_id"]: root for root in roots}
    for row in rows:
        root = expected[row["root_id"]]
        for name in (*ROOT_ROW_FIELDS, "teacher_width", "depth"):
            expected_value = root.get(name)
            if (
                name in root
                and row.get("teacher_depth" if name == "depth" else name)
                != expected_value
            ):
                raise ValueError(f"Shard root {name} differs: {final}")
    return published["rows"], dropped


def _sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _publish_shard(output, index, group, records):
    final = output / f"shard-{index:06d}"
    temporary = output / f".shard-{index:06d}.{uuid4().hex}.tmp"
    dropped = [
        root["root_id"]
        for root, record in zip(group, records, strict=True)
        if record is None
    ]
    presentations = {root["root_id"]: (root["presentation"],) for root in group}
    records = [record for record in records if record is not None]
    try:
        payload = _write_shard(temporary, records, presentations, dropped)
        for path in temporary.iterdir():
            with path.open("rb") as handle:
                os.fsync(handle.fileno())
        _sync_directory(temporary)
        temporary.rename(final)
    finally:
        shutil.rmtree(temporary, ignore_errors=True)
    return payload["rows"], dropped


class _RootCache:
    """Per-root synthesized-record checkpoints beside a release's shards.

    Every successfully collected root is pickled under ``.roots`` so an
    interrupted run recollects only roots that never completed. Entries are
    tied to the release identity; an unreadable or root-mismatching entry
    silently degrades to recollection, since a cache may never corrupt a
    release. Failure records count attempts across runs so a permanently
    failing root stops being retried without ever being dropped silently.
    Dropped roots (engine timeouts) persist as markers so a resumed run
    never recollects them.
    """

    def __init__(self, output):
        self.directory = output / ".roots"
        self.directory.mkdir(exist_ok=True)

    @staticmethod
    def _key(root):
        # Root ids are opaque strings (FEN-derived ids contain "/" and "|"),
        # never safe to interpolate into a path.
        return hashlib.sha256(root["root_id"].encode("utf-8")).hexdigest()

    def _shard(self, index):
        return self.directory / f"shard-{index:06d}"

    def has_checkpoints(self, index):
        return self._shard(index).is_dir()

    def load(self, index, root):
        path = self._shard(index) / f"{self._key(root)}.pkl"
        try:
            with path.open("rb") as handle:
                record = pickle.load(handle)
        except (
            OSError,
            EOFError,
            ValueError,
            TypeError,
            AttributeError,
            ImportError,
            pickle.UnpicklingError,
        ):
            return None
        if getattr(record, "root", None) != root:
            return None
        return record

    def store(self, index, root, record):
        shard = self._shard(index)
        key = self._key(root)
        shard.mkdir(parents=True, exist_ok=True)
        temporary = shard / f".{key}.{uuid4().hex}.tmp"
        try:
            with temporary.open("wb") as handle:
                pickle.dump(record, handle, protocol=5)
            temporary.replace(shard / f"{key}.pkl")
            (shard / f"{key}.error.json").unlink(missing_ok=True)
        finally:
            temporary.unlink(missing_ok=True)

    def failure(self, index, root):
        path = self._shard(index) / f"{self._key(root)}.error.json"
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if (
            not isinstance(record, dict)
            or record.get("root_id") != root["root_id"]
            or not _is_int(record.get("attempts"), 1)
            or not isinstance(record.get("error"), str)
        ):
            return None
        return record

    def record_failure(self, index, root, error):
        failure = self.failure(index, root)
        attempts = (failure["attempts"] if failure is not None else 0) + 1
        shard = self._shard(index)
        shard.mkdir(parents=True, exist_ok=True)
        key = self._key(root)
        path = shard / f"{key}.error.json"
        temporary = shard / f".{path.name}.{uuid4().hex}.tmp"
        temporary.write_text(
            json.dumps(
                {
                    "root_id": root["root_id"],
                    "attempts": attempts,
                    "error": str(error),
                }
            )
            + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
        return attempts

    def dropped(self, index, root):
        path = self._shard(index) / f"{self._key(root)}.dropped.json"
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if (
            not isinstance(record, dict)
            or record.get("root_id") != root["root_id"]
            or not isinstance(record.get("error"), str)
        ):
            return None
        return record

    def record_dropped(self, index, root, error):
        shard = self._shard(index)
        shard.mkdir(parents=True, exist_ok=True)
        key = self._key(root)
        path = shard / f"{key}.dropped.json"
        temporary = shard / f".{path.name}.{uuid4().hex}.tmp"
        temporary.write_text(
            json.dumps({"root_id": root["root_id"], "error": str(error)}) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)

    def clear_shard(self, index):
        shutil.rmtree(self._shard(index), ignore_errors=True)


def _cached_or_capped(cache, index, root):
    """A root's checkpoint hit, its exhausted failure record, or its drop."""
    cached = cache.load(index, root)
    if cached is not None:
        return cached, None, False
    failure = cache.failure(index, root)
    if failure is not None and failure["attempts"] >= MAX_ROOT_ATTEMPTS:
        return None, failure["error"], False
    return None, None, cache.dropped(index, root) is not None


def _note_dropped(cache, index, root):
    cache.record_dropped(index, root, "engine timed out")
    print(
        f"shard {index:06d} root {root['root_id']}: dropped after engine timeout",
        flush=True,
    )


def _note_failure(cache, run, index, root, error):
    attempts = cache.record_failure(index, root, error)
    run["failures"] += 1
    print(
        f"shard {index:06d} root {root['root_id']}: collection failed "
        f"({attempts}/{MAX_ROOT_ATTEMPTS}): {error}",
        flush=True,
    )
    if run["failures"] > MAX_RUN_FAILURES:
        raise CollectionError(
            f"over {MAX_RUN_FAILURES} failed root attempts in one run; "
            "treating the failures as systemic"
        )
    return str(error)


def _release_metadata(identity):
    return {
        "format_version": DATA_FORMAT_VERSION,
        "grammar_version": TRACE_GRAMMAR_VERSION,
        "tokenizer_version": CHESS_TOKENIZER_VERSION,
        **identity,
    }


FINAL_SUFFIX_OPS = frozenset({"final", "final_evaluate", "final_pv", "end"})
SEARCH_FIELDS = frozenset({"hash_mb", "timeout_seconds", "syzygy_probe_limit"})
BOARD_FIELDS_LEGACY = frozenset({"board_descent_hazard", "board_frontier_p"})
BOARD_FIELDS = frozenset({"omit_all", "descent_hazard", "frontier_p"})
PRESENTATION_FIELDS_LEGACY = frozenset(
    {
        "zero",
        "full",
        "random",
        "last_root",
        "random_min_fraction",
        "random_max_fraction",
    }
)
PRESENTATION_FIELDS = frozenset(
    {"zero", "full", "random", "last_root", "random_cut_range"}
)
SYNTHESIS_FIELDS_V2 = frozenset({"confirmatory_repetition", "claim_draw"})
SYNTHESIS_FIELDS = frozenset({"claim_draw", "traversal", "reorder", "refuted", "board"})
TRAVERSAL_FIELDS = frozenset(
    {
        "modes",
        "sparse_extra_rounds",
        "narrow_candidates",
        "focused_candidates",
        "focused_rounds",
    }
)
REORDER_FIELDS = frozenset({"probability"})
REFUTED_FIELDS = frozenset({"drop_all", "keep_all", "partial_keep_range"})
TEACHER_FIELDS = frozenset({"schema_version", "value_mate", "max_ply"})


def _is_int(value, minimum=None):
    if not isinstance(value, int) or isinstance(value, bool):
        return False
    return minimum is None or value >= minimum


def _is_probability(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and 0.0 <= float(value) <= 1.0
    )


def _is_probability_range(value, *, strict=False):
    if not isinstance(value, list) or len(value) != 2:
        return False
    low, high = value
    if not (_is_probability(low) and _is_probability(high)):
        return False
    return float(low) < float(high) if strict else float(low) <= float(high)


def _is_int_range(value, minimum=1):
    if not isinstance(value, list) or len(value) != 2:
        return False
    low, high = value
    return _is_int(low, minimum) and _is_int(high, low)


def _release_identity_contract(release, root_count):
    required = {
        "teacher",
        "engine",
        "search",
        "board",
        "presentation",
        "synthesis",
        "root_selection",
        "recipe",
    }
    missing = required - release.keys()
    if missing:
        raise ValueError(f"Release identity is missing {sorted(missing)[0]}")
    metadata = {key: release[key] for key in required}
    recipe = parse_recipe(metadata["recipe"])

    teacher = metadata["teacher"]
    if not isinstance(teacher, dict) or set(teacher) != TEACHER_FIELDS:
        raise ValueError("Release teacher identity is incomplete")
    if teacher["schema_version"] not in (SIDECAR_SCHEMA, SIDECAR_SCHEMA_WIDE):
        raise ValueError("Release teacher schema is unsupported")
    if not _is_int(teacher["value_mate"], 1) or not _is_int(teacher["max_ply"], 1):
        raise ValueError("Release teacher mate constants are invalid")

    engine = metadata["engine"]
    if (
        not isinstance(engine, dict)
        or not engine.get("name")
        or not isinstance(engine["name"], str)
    ):
        raise ValueError("Release engine identity is incomplete")

    search = metadata["search"]
    if not isinstance(search, dict) or not SEARCH_FIELDS <= search.keys():
        raise ValueError("Release identity has incomplete search settings")
    if not _is_int(search["hash_mb"], 1):
        raise ValueError("Release search limits are invalid")
    if not _is_int(search["syzygy_probe_limit"], 0) or search["syzygy_probe_limit"] > 7:
        raise ValueError("Release tablebase probe limit is invalid")

    board = metadata["board"]
    if not isinstance(board, dict) or set(board) not in (
        BOARD_FIELDS,
        BOARD_FIELDS_LEGACY,
    ):
        raise ValueError("Release BOARD identity is incomplete")
    if not all(_is_probability(value) for value in board.values()):
        raise ValueError("Release BOARD probabilities are invalid")

    presentation = metadata["presentation"]
    if not isinstance(presentation, dict) or set(presentation) not in (
        PRESENTATION_FIELDS,
        PRESENTATION_FIELDS_LEGACY,
    ):
        raise ValueError("Release presentation identity is incomplete")
    fractions = [presentation[name] for name in ("zero", "full", "random", "last_root")]
    if not all(_is_probability(value) for value in fractions):
        raise ValueError("Release presentation fractions are invalid")
    if abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError("Release presentation fractions do not sum to one")
    if any(
        presentation[name] != dict(recipe.presentations).get(name, 0.0)
        for name in PRESENTATION_NAMES
    ):
        raise ValueError("Release presentation fractions differ from the recipe")
    if "random_cut_range" in presentation:
        if not _is_probability_range(presentation["random_cut_range"], strict=True):
            raise ValueError("Release random cut interval is invalid")
    elif not (
        _is_probability(presentation["random_min_fraction"])
        and _is_probability(presentation["random_max_fraction"])
        and presentation["random_min_fraction"] < presentation["random_max_fraction"]
    ):
        raise ValueError("Release random cut interval is invalid")

    synthesis = metadata["synthesis"]
    grammar_version = release.get("grammar_version", TRACE_GRAMMAR_VERSION)
    if (
        grammar_version == 2
        and isinstance(synthesis, dict)
        and set(synthesis) == SYNTHESIS_FIELDS_V2
    ):
        if synthesis["confirmatory_repetition"] != "faithful":
            raise ValueError("Release confirmatory repetitions are not faithful")
        if not isinstance(synthesis["claim_draw"], bool):
            raise ValueError("Release draw claim setting is invalid")
    else:
        if not isinstance(synthesis, dict) or set(synthesis) != SYNTHESIS_FIELDS:
            raise ValueError("Release synthesis identity is incomplete")
        if not isinstance(synthesis["claim_draw"], bool):
            raise ValueError("Release draw claim setting is invalid")
        traversal = synthesis["traversal"]
        if not isinstance(traversal, dict) or set(traversal) != TRAVERSAL_FIELDS:
            raise ValueError("Release synthesis traversal identity is incomplete")
        parse_traversal_modes(traversal["modes"])
        if (
            not _is_int_range(traversal["sparse_extra_rounds"], 1)
            or not _is_int_range(traversal["narrow_candidates"], 2)
            or not _is_int_range(traversal["focused_candidates"], 2)
            or not _is_int_range(traversal["focused_rounds"], 2)
        ):
            raise ValueError("Release synthesis traversal ranges are invalid")
        reorder = synthesis["reorder"]
        if (
            not isinstance(reorder, dict)
            or set(reorder) != REORDER_FIELDS
            or not _is_probability(reorder["probability"])
        ):
            raise ValueError("Release synthesis reorder identity is invalid")
        refuted = synthesis["refuted"]
        if (
            not isinstance(refuted, dict)
            or set(refuted) != REFUTED_FIELDS
            or not _is_probability(refuted["drop_all"])
            or not _is_probability(refuted["keep_all"])
            or float(refuted["drop_all"]) + float(refuted["keep_all"]) > 1.0 + 1e-9
            or not _is_probability_range(refuted["partial_keep_range"])
        ):
            raise ValueError("Release synthesis refuted identity is invalid")
        syn_board = synthesis["board"]
        if (
            not isinstance(syn_board, dict)
            or set(syn_board) != BOARD_FIELDS
            or not all(_is_probability(value) for value in syn_board.values())
        ):
            raise ValueError("Release synthesis board identity is invalid")

    root_selection = metadata["root_selection"]
    if (
        not isinstance(root_selection, dict)
        or not _is_int(root_selection.get("seed"))
        or not isinstance(root_selection.get("counts"), dict)
        or set(root_selection["counts"]) != {"train", "val"}
        or not all(_is_int(value, 0) for value in root_selection["counts"].values())
        or sum(root_selection["counts"].values()) != root_count
    ):
        raise ValueError("Release root selection identity is incomplete")
    return metadata


def validate_release_identity(release):
    rows = sum(shard["rows"] for shard in release["shards"])
    if rows < 1:
        raise ValueError("A release needs completed rows")
    # The root-selection identity describes the selected roots, which are the
    # published rows plus the dropped ones.
    dropped = release.get("dropped", [])
    return _release_identity_contract(release, rows + len(dropped))


def _read_shard_metadata(release_dir, shard):
    directory = Path(release_dir) / shard["path"]
    manifest = load_manifest(directory / "manifest.json")
    if manifest["rows"] != shard["rows"]:
        raise ValueError(f"Shard row count differs from its release: {directory}")
    roots = read_root_rows(directory)
    if len(roots) != manifest["rows"]:
        raise ValueError(f"Shard roots do not match its manifest: {directory}")
    return manifest, roots


def verify_shard_files(release_dir, shard):
    """Diagnose a published shard's metadata and ragged array contract."""
    manifest, roots = _read_shard_metadata(release_dir, shard)
    directory = Path(release_dir) / shard["path"]
    arrays = load_trace_arrays(directory)
    validate_trace_arrays(arrays, rows=len(roots))
    return manifest, roots, arrays


def _validate_shard_rows(
    release_dir,
    shard,
    presentations,
    recipe,
    traversal_modes,
    focused_rounds_max,
    seed,
    expected_roots=None,
):
    directory = Path(release_dir) / shard["path"]
    manifest, rows, arrays = verify_shard_files(release_dir, shard)
    identities = []
    counts = Counter()
    state_total = 0
    board_responses = 0
    max_trace = 0
    max_teacher_width = 0
    presentations_seen = Counter()
    for index, row in enumerate(rows):
        root_id = row.get("root_id")
        presentation = row_presentation(row)
        if (
            not isinstance(root_id, str)
            or presentation not in presentations
            or row["split"] not in {"train", "val"}
            or row["turn"] not in {"white", "black"}
        ):
            raise ValueError(f"Release row identity is invalid: {directory}")
        teacher_width = row.get("teacher_width")
        depth = row.get("teacher_depth")
        if not _is_int(teacher_width, 1) or not _is_int(depth, 1):
            raise ValueError(f"Release teacher settings are invalid: {root_id}")
        board = rules.Board(row["fen"])
        legal_width = board.legal_move_count()
        width, expected_depth = sample_search(recipe, seed, root_id)
        expected_width = legal_width if width == "full" else width
        if teacher_width != expected_width:
            raise ValueError(f"Release teacher width differs: {root_id}")
        if depth != expected_depth:
            raise ValueError(f"Release depth differs: {root_id}")
        if presentation != sample_presentation(recipe, seed, root_id):
            raise ValueError(f"Release presentation differs from the recipe: {root_id}")
        if expected_roots is not None:
            expected = expected_roots.get(root_id)
            if expected is None:
                raise ValueError(f"Release contains an unselected root: {root_id}")
            for name in (*ROOT_ROW_FIELDS, "teacher_width", "depth"):
                expected_value = expected.get(name)
                if (
                    name in expected
                    and row.get("teacher_depth" if name == "depth" else name)
                    != expected_value
                ):
                    raise ValueError(
                        f"Release root {name} differs from its selection: {root_id}"
                    )
        if board.turn != (row["turn"] == "white"):
            raise ValueError(f"Root turn disagrees with FEN: {root_id}")
        max_teacher_width = max(max_teacher_width, teacher_width)
        repetition = row["repetition"]
        if not _is_int(repetition, 1) or repetition > 4:
            raise ValueError(f"Root repetition is out of range: {root_id}")
        length = int(arrays["trace_atom_count"][index])
        tokens = arrays["trace_atom_ids"][index]
        program = replay(
            tokens,
            row["fen"],
            repetition,
        )
        max_trace = max(max_trace, length)

        final_index = next(
            step.start for step in program.steps if step.operation == "final"
        )
        if row["final_move"] != program.final_move:
            raise ValueError(f"FINAL move differs from the trace: {root_id}")
        if (
            program.final_move == CLAIM_DRAW_UCI
            and repetition < 3
            and board.halfmove_clock < 100
        ):
            raise ValueError(f"Draw claim is not justified: {root_id}")
        if presentation == "zero":
            if final_index:
                raise ValueError(f"Zero presentation contains thought: {root_id}")
            if "synthesis" in row and row["synthesis"] != {"presentation": "zero"}:
                raise ValueError(f"Zero row synthesis metadata is invalid: {root_id}")
        else:
            thought_steps = [step for step in program.steps if step.start < final_index]
            if not thought_steps or not any(
                step.operation == "move" and len(step.path) == 1
                for step in thought_steps
            ):
                raise ValueError(f"Nonzero presentation has no root move: {root_id}")
            narrated_rounds = sum(step.operation == "depth" for step in thought_steps)
            if narrated_rounds > depth:
                raise ValueError(f"Trace rounds exceed the requested depth: {root_id}")
            mode = sample_traversal_mode(traversal_modes, seed, root_id)
            if "synthesis" in row:
                meta = row["synthesis"]
                if (
                    not isinstance(meta, dict)
                    or meta.get("presentation") != presentation
                    or not {"traversal", "reorder", "refuted", "board"} <= meta.keys()
                ):
                    raise ValueError(
                        f"Nonzero row synthesis metadata is invalid: {root_id}"
                    )
                if meta["board"]["count"] != sum(
                    step.operation == "board" for step in thought_steps
                ):
                    raise ValueError(
                        f"Row synthesis board count disagrees with trace: {root_id}"
                    )
                if meta["refuted"]["kept"] != sum(
                    step.operation == "refuted" for step in thought_steps
                ):
                    raise ValueError(
                        f"Row synthesis refuted count disagrees with trace: {root_id}"
                    )
                if meta["traversal"]["root_candidates"] != len(
                    {
                        step.path[0]
                        for step in thought_steps
                        if step.operation == "evaluate" and len(step.path) == 1
                    }
                ):
                    raise ValueError(
                        f"Row synthesis root_candidates disagrees with trace: {root_id}"
                    )
                if meta["traversal"]["depth_markers"] != (narrated_rounds > 0):
                    raise ValueError(
                        f"Row synthesis depth_markers disagrees with trace: {root_id}"
                    )
            if presentation == "full":
                last_thought = thought_steps[-1]
                if last_thought.operation != "evaluate" or last_thought.path != ():
                    raise ValueError(
                        f"Complete thought does not end with a root evaluation: {root_id}"
                    )
                if mode == "full_id":
                    if (
                        narrated_rounds != depth
                        or thought_steps[0].operation != "depth"
                    ):
                        raise ValueError(
                            f"Trace rounds differ from the requested depth: {root_id}"
                        )
                elif mode == "sparse_id":
                    expected_max = depth if depth <= 3 else depth - 1
                    if (
                        thought_steps[0].operation != "depth"
                        or not 1 <= narrated_rounds <= expected_max
                    ):
                        raise ValueError(
                            f"Sparse trace rounds are out of range: {root_id}"
                        )
                elif mode in {
                    "deepest_full",
                    "deepest_narrow",
                    "focused_interleaved",
                    "focused_per_move",
                }:
                    if narrated_rounds != 0 or thought_steps[0].operation != "move":
                        raise ValueError(
                            f"Direct trace contains unexpected DEPTH: {root_id}"
                        )
                elif mode == "focused_rounds":
                    max_rounds = 0 if depth == 1 else min(focused_rounds_max, depth)
                    if narrated_rounds > max_rounds or (
                        depth > 1 and thought_steps[0].operation != "depth"
                    ):
                        raise ValueError(
                            f"Focused trace rounds are out of range: {root_id}"
                        )
        mate_distance = None
        mate_index = final_index + 3
        if mate_index < len(tokens) and MATE_WIN <= int(tokens[mate_index]) < PAD:
            token = int(tokens[mate_index])
            mate_distance = (
                -(token - MATE_LOSS) if token >= MATE_LOSS else token - MATE_WIN
            )
        if row.get("mate_distance") != mate_distance:
            raise ValueError(f"FINAL mate distance differs from the trace: {root_id}")
        expected_value = row["final_value"]
        if mate_distance is None:
            # The column stores thousandth-resolution WDL values as float32.
            if (
                expected_value is None
                or not math.isfinite(expected_value)
                or not -1 <= expected_value <= 1
            ):
                raise ValueError(f"Final value differs from the trace: {root_id}")
            rounded = round(expected_value, 3)
            if (
                np.float32(rounded) != np.float32(expected_value)
                or VALUE + value_bin(rounded) != tokens[final_index + 2]
            ):
                raise ValueError(f"Final value differs from the trace: {root_id}")
        elif expected_value is not None:
            raise ValueError(f"Mate trace has a scalar final value: {root_id}")
        identities.append((root_id, presentation))
        counts[row["split"]] += 1
        counts[presentation] += 1
        state_total += sum(
            step.operation not in FINAL_SUFFIX_OPS for step in program.steps
        )
        board_responses += sum(step.operation == "board" for step in program.steps)
        presentations_seen[root_id] += 1
    if any(count != 1 for count in presentations_seen.values()):
        raise ValueError(f"A shard root has the wrong row count: {directory}")
    return {
        "identities": identities,
        "counts": counts,
        "states": state_total,
        "board_responses": board_responses,
        "max_trace": max_trace,
        "max_teacher_width": max_teacher_width,
    }


_VALIDATION_CONTEXT = None


def _init_validation_worker(*context):
    global _VALIDATION_CONTEXT
    _VALIDATION_CONTEXT = context


def _validate_shard(shard):
    directory, *arguments = _VALIDATION_CONTEXT
    return _validate_shard_rows(directory, shard, *arguments)


def validate_release(directory, roots=None, workers=8):
    """Validate every file and replay every row of a complete sharded release."""
    if workers < 1:
        raise ValueError("Validation workers must be positive")
    directory = Path(directory)
    release = read_release(directory)
    if not release:
        raise FileNotFoundError(directory / "release.json")
    dropped = release.get("dropped", [])
    if not isinstance(dropped, list):
        raise ValueError("Release dropped list is invalid")
    dropped_ids = set()
    for entry in dropped:
        if (
            not isinstance(entry, dict)
            or set(entry) != {"root_id", "shard"}
            or not isinstance(entry["root_id"], str)
            or not _is_int(entry["shard"], 0)
            or entry["root_id"] in dropped_ids
        ):
            raise ValueError("Release dropped entries are invalid")
        dropped_ids.add(entry["root_id"])
    if release.get("format_version") not in READABLE_DATA_FORMATS:
        raise ValueError("Release format version is unsupported")
    if release.get("grammar_version") not in READABLE_GRAMMAR_VERSIONS:
        raise ValueError("Release metadata grammar_version is unsupported")
    if release.get("tokenizer_version") != CHESS_TOKENIZER_VERSION:
        raise ValueError("Release metadata tokenizer_version is unsupported")
    complete = sum(shard["rows"] for shard in release["shards"])
    metadata = validate_release_identity(release)
    teacher = metadata["teacher"]
    recipe = parse_recipe(metadata["recipe"])
    traversal_modes = (
        FAITHFUL_MODES
        if release["grammar_version"] == 2
        else parse_traversal_modes(metadata["synthesis"]["traversal"]["modes"])
    )
    focused_rounds_max = (
        3
        if release["grammar_version"] == 2
        else metadata["synthesis"]["traversal"]["focused_rounds"][1]
    )
    seed = metadata["root_selection"]["seed"]
    presentations = tuple(name for name, _ in recipe.presentations)
    expected = None
    if roots is not None:
        root_records = list(roots)
        expected = {row["root_id"]: row for row in root_records}
        if len(expected) != len(root_records):
            raise ValueError("External root records contain duplicate root ids")
    seen = set()
    seen_roots = set()
    counts = Counter()
    states = 0
    board_responses = 0
    max_trace = 0
    max_teacher_width = 0

    context = (
        presentations,
        recipe,
        traversal_modes,
        focused_rounds_max,
        seed,
        expected,
    )
    with ExitStack() as stack:
        if workers == 1:
            results = (
                _validate_shard_rows(directory, shard, *context)
                for shard in release["shards"]
            )
        else:
            pool = stack.enter_context(
                ProcessPoolExecutor(
                    max_workers=workers,
                    mp_context=get_context("spawn"),
                    initializer=_init_validation_worker,
                    initargs=(directory, *context),
                )
            )
            results = pool.map(_validate_shard, release["shards"])
        for result in results:
            for root_id, presentation in result["identities"]:
                key = (root_id, presentation)
                if key in seen:
                    raise ValueError(f"Duplicate release row: {key}")
                seen.add(key)
                seen_roots.add(root_id)
            counts.update(result["counts"])
            states += result["states"]
            board_responses += result["board_responses"]
            max_trace = max(max_trace, result["max_trace"])
            max_teacher_width = max(max_teacher_width, result["max_teacher_width"])
    if teacher["schema_version"] == SIDECAR_SCHEMA and max_teacher_width > 1:
        raise ValueError("Release rows exceed its teacher schema")
    # A wide-schema release whose wide roots were all dropped is valid: the
    # schema is a property of the recipe, the rows a property of the survivors.
    if len(seen_roots) != complete or len(seen) != complete:
        raise ValueError("Release rows do not match its roots")
    if dropped_ids & seen_roots:
        raise ValueError("A dropped root appears in the release")
    if expected is not None:
        if not dropped_ids <= set(expected):
            raise ValueError("Release drops an unselected root")
        wanted = {
            (root_id, sample_presentation(recipe, seed, root_id))
            for root_id in expected
            if root_id not in dropped_ids
        }
        if seen != wanted:
            raise ValueError("Release does not contain exactly the selected roots")
    result = {
        "ok": True,
        "roots": complete,
        "rows": len(seen),
        "states": states,
        "board_responses": board_responses,
        "max_trace": max_trace,
        "counts": dict(counts),
        "shards": len(release["shards"]),
    }
    write_manifest(directory / "validation.json", result)
    return result


def sample_root_settings(roots, config, seed):
    """Derive per-root settings from the active recipe and stable root ids."""
    sampled = []
    for root in roots:
        result = dict(root)
        width, result["depth"] = sample_search(config.sampling, seed, root["root_id"])
        legal_width = rules.Board(root["fen"]).legal_move_count()
        result["teacher_width"] = legal_width if width == "full" else width
        result["effective_width"] = min(result["teacher_width"], legal_width)
        result["presentation"] = sample_presentation(
            config.sampling, seed, root["root_id"]
        )
        sampled.append(result)
    return sampled


def _engine_sidecar(engine, root):
    from tempfile import TemporaryDirectory

    width, depth = _root_teacher(root)
    with TemporaryDirectory(prefix="pondera-sidecar-") as directory:
        trace_path = Path(directory) / "trace.jsonl"
        try:
            bestmove = engine.search(root["fen"], trace_path, width, depth)
        except EngineTimeoutError as error:
            raise EngineTimeoutError(f"{error} for root {root['root_id']}") from error
        except CollectionError as error:
            raise CollectionError(f"{error} for root {root['root_id']}") from error
        if not trace_path.is_file():
            raise CollectionError(f"Engine wrote no sidecar for root {root['root_id']}")
        with trace_path.open("rb") as handle:
            try:
                sidecar = decode_sidecar(handle)
            except ValueError as error:
                # A truncated or malformed sidecar is an engine-side failure,
                # so the root is isolated and retried like any lost search.
                # (SynthesisError and orjson.JSONDecodeError are ValueErrors.)
                raise CollectionError(
                    f"Engine wrote a malformed sidecar for root"
                    f" {root['root_id']}: {error}"
                ) from error
    return sidecar, bestmove


def _process_root(
    root,
    config,
    sidecar,
    bestmove=None,
    engine_name=None,
    teacher=None,
    *,
    check_session=True,
):
    """Synthesize one decoded producer record after checking search completion."""
    _check_sidecar(
        root,
        sidecar,
        config,
        engine_name or sidecar.engine,
        teacher,
        check_session=check_session,
    )
    if bestmove is not None and sidecar.search_end["bestmove"] != bestmove:
        raise CollectionError(
            f"bestmove differs from the sidecar for {root['root_id']}"
        )
    return _synthesize_validated_root(sidecar, root, config)


def _provider_lines(provider, root):
    value = provider(root) if callable(provider) else provider[root["root_id"]]
    if isinstance(value, tuple) and len(value) == 2 and isinstance(value[1], str):
        return value
    if isinstance(value, (str, bytes)):
        return str(value).splitlines(), None
    return list(value), None


def _collect_root(root, config, engine, engine_name, teacher, provider=None):
    """Build one row without cyclic-GC scans of temporary acyclic events."""
    enabled = gc.isenabled()
    gc.disable()
    try:
        if provider is not None:
            lines, bestmove = _provider_lines(provider, root)
            sidecar = decode_sidecar(lines)
        else:
            sidecar, bestmove = _engine_sidecar(engine, root)
        try:
            result = _process_root(
                root,
                config,
                sidecar,
                bestmove=bestmove,
                engine_name=None if provider is not None else engine_name,
                teacher=teacher,
                check_session=engine is None or not engine.session_checked,
            )
            if engine is not None:
                engine.session_checked = True
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as error:
            if provider is not None:
                raise
            # Diagnose producer data only on failure. Valid sidecars leave
            # synthesis bugs visible, without replaying every healthy search.
            try:
                parse_sidecar(
                    (json.dumps(event) for event in sidecar.events),
                    teacher_width=root["teacher_width"],
                )
            except (ValueError, KeyError, IndexError, TypeError, AttributeError):
                raise CollectionError(
                    f"Engine wrote an invalid sidecar for root {root['root_id']}:"
                    f" {error}"
                ) from error
            raise
        # Release the event graph before automatic collection resumes.
        del sidecar
        return result
    finally:
        if enabled:
            gc.enable()


def _close_direct_engine():
    global _DIRECT_ENGINE
    if _DIRECT_ENGINE is not None:
        _DIRECT_ENGINE.close(force=True)
        _DIRECT_ENGINE = None


def _direct_worker(index, root):
    global _DIRECT_ENGINE, _DIRECT_WORKING
    try:
        _DIRECT_WORKING = True
        if _DIRECT_STOPPING.is_set():
            raise InterruptedError("Curation stopped")
        # Startup failures abort the run before a root attempt is counted.
        if _DIRECT_ENGINE is None:
            _DIRECT_ENGINE = _start_engine(_DIRECT_ENGINE_PATH, _DIRECT_CONFIG)
        record = _collect_root(
            root, _DIRECT_CONFIG, _DIRECT_ENGINE, _DIRECT_NAME, _DIRECT_TEACHER
        )
        _DIRECT_CACHE.store(index, root, record)
    except BaseException:
        _close_direct_engine()
        raise
    finally:
        _DIRECT_WORKING = False


def _interrupt_direct_worker(signum, frame):
    # Interrupting an idle worker can break the executor's queue receive.
    # SIGTERM remains available for the executor to terminate a broken pool.
    if _DIRECT_WORKING:
        signal.signal(signal.SIGUSR1, signal.SIG_IGN)
        raise InterruptedError("Curation stopped")


def _init_direct_worker(
    config, engine_path, engine_name, teacher, cache, stopping, worker_pids
):
    global _DIRECT_CONFIG, _DIRECT_ENGINE, _DIRECT_ENGINE_PATH, _DIRECT_NAME
    global _DIRECT_TEACHER, _DIRECT_CACHE, _DIRECT_STOPPING, _DIRECT_WORKING
    _DIRECT_CONFIG = config
    _DIRECT_ENGINE_PATH = engine_path
    _DIRECT_ENGINE = None
    _DIRECT_CACHE = cache
    _DIRECT_STOPPING = stopping
    _DIRECT_WORKING = False
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGUSR1, _interrupt_direct_worker)
    Finalize(None, _close_direct_engine, exitpriority=10)
    _DIRECT_NAME = engine_name
    _DIRECT_TEACHER = teacher
    with worker_pids.get_lock():
        worker_pids[worker_pids[:].index(0)] = os.getpid()


def _synthesize_groups(
    groups, config, engine_path, engine_name, teacher, provider, workers, cache, run
):
    """Refill a bounded set of root searches across shard boundaries.

    Yields ``(index, group, records, failures)`` per group, where ``failures``
    maps positions of uncollected roots to their last collection error.
    Parallel workers leave their records on disk for the publisher. A
    group with failures is not publishable; its collected roots are
    checkpointed, so retrying it recollects only the missing roots.
    """
    if provider is not None or workers == 1:
        engine = None
        try:
            for index, group in groups:
                records = [None] * len(group)
                failures = {}
                has_checkpoints = cache.has_checkpoints(index)
                for position, root in enumerate(group):
                    cached, capped, dropped = (
                        _cached_or_capped(cache, index, root)
                        if has_checkpoints
                        else (None, None, False)
                    )
                    if cached is not None:
                        records[position] = cached
                        continue
                    if capped is not None:
                        failures[position] = capped
                        continue
                    if dropped:
                        continue
                    if provider is None and engine is None:
                        engine = _start_engine(engine_path, config)
                    try:
                        record = _collect_root(
                            root, config, engine, engine_name, teacher, provider
                        )
                    except EngineTimeoutError:
                        _note_dropped(cache, index, root)
                        if engine is not None:
                            engine.close(force=True)
                            engine = None
                        continue
                    except CollectionError as error:
                        failures[position] = _note_failure(
                            cache, run, index, root, error
                        )
                        if engine is not None:
                            engine.close(force=True)
                            engine = None
                        continue
                    cache.store(index, root, record)
                    records[position] = record
                yield index, group, records, failures
        finally:
            if engine is not None:
                engine.close(force=True)
        return
    pending = {}
    active = {}
    completed = deque()

    def finished(index):
        state = active[index]
        state["remaining"] -= 1
        if state["remaining"] == 0:
            completed.append(index)

    def missing_roots():
        for index, group in groups:
            active[index] = {"group": group, "remaining": len(group), "failures": {}}
            has_checkpoints = cache.has_checkpoints(index)
            for position, root in enumerate(group):
                cached, capped, dropped = (
                    _cached_or_capped(cache, index, root)
                    if has_checkpoints
                    else (None, None, False)
                )
                if cached is not None or capped is not None or dropped:
                    if capped is not None:
                        active[index]["failures"][position] = capped
                    del cached
                    finished(index)
                else:
                    yield index, position, root
            # Let the coordinator publish a fully cached shard before opening
            # another group.
            yield None

    missing = missing_roots()
    context = get_context("spawn")
    stopping = context.Event()
    worker_pids = context.Array("i", workers)
    pool = ProcessPoolExecutor(
        max_workers=workers,
        mp_context=context,
        initializer=_init_direct_worker,
        initargs=(
            config,
            engine_path,
            engine_name,
            teacher,
            cache,
            stopping,
            worker_pids,
        ),
    )
    try:
        exhausted = object()
        while True:
            item = None
            while len(pending) < 2 * workers and not completed:
                item = next(missing, exhausted)
                if item is exhausted:
                    break
                if item is None:
                    continue
                index, position, root = item
                pending[pool.submit(_direct_worker, index, root)] = (index, position)
            if completed:
                while completed:
                    index = completed.popleft()
                    state = active.pop(index)
                    yield index, state["group"], None, state["failures"]
                continue
            if not pending:
                if item is exhausted:
                    break
                continue
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                index, position = pending.pop(future)
                state = active[index]
                group, failures = state["group"], state["failures"]
                root = group[position]
                try:
                    future.result()
                except EngineStartupError:
                    raise
                except EngineTimeoutError:
                    _note_dropped(cache, index, root)
                except CollectionError as error:
                    failures[position] = _note_failure(cache, run, index, root, error)
                finished(index)
    except BaseException:
        stopping.set()
        # Python 3.13 has no public executor method to interrupt workers.
        # Interrupt searches before joining, including engine startup waits.
        with worker_pids.get_lock():
            pids = worker_pids[:]
        for pid in pids:
            if pid:
                try:
                    os.kill(pid, signal.SIGUSR1)
                except ProcessLookupError:
                    pass
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def _search_identity(config):
    settings = config.search_dict()
    path = config.search.syzygy_path
    if path is not None:
        tables = Path(path)
        if not tables.is_dir() or not any(tables.glob("*.rtbw")):
            raise ValueError(f"Syzygy tablebases are unusable: {path}")
        settings["syzygy_tables"] = sorted(
            entry.name
            for entry in tables.iterdir()
            if entry.suffix in {".rtbw", ".rtbz"}
        )
    return settings


def _identity_for(config, counts, engine_name):
    wide = any(
        probability and width != 1 for (width, _), probability in config.sampling.joint
    )
    return {
        "teacher": {
            "schema_version": SIDECAR_SCHEMA_WIDE if wide else SIDECAR_SCHEMA,
            "value_mate": 32000,
            "max_ply": 246,
        },
        "engine": {"name": engine_name},
        "search": _search_identity(config),
        "board": config.board_dict(),
        "presentation": config.presentation_dict(),
        "synthesis": config.synthesis_dict(),
        "root_selection": {"seed": config.seed, "counts": counts},
        "recipe": config.sampling.identity(),
    }


@contextmanager
def _release_lock(output_dir):
    with (output_dir / ".release.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def produce_shards(
    roots,
    output_dir,
    config,
    sidecar_for_root=None,
    identity=None,
    shard_size=None,
    workers=None,
    start_shard=0,
    end_shard=None,
    engine="stockfish",
):
    """Produce shards directly from roots, with optional fixture sidecars.

    ``sidecar_for_root`` is a callable/mapping used by tests and offline
    converters. When it is omitted, each worker resets its instrumented
    engine for each root; sidecars exist only in temporary directories.

    Every collected root is checkpointed under ``<output>/.roots`` until its
    shard is registered, so an interrupted run recollects only missing roots.
    A root whose engine exceeds the per-root timeout is dropped without
    retry and recorded under ``dropped`` in the release. Any other
    ``CollectionError`` is isolated from its shard mates, retried in a
    second pass, and retried across runs up to ``MAX_ROOT_ATTEMPTS``; if any
    roots remain failed after everything else is published, the run raises
    one summary error and keeps the checkpoints. The cache directory is
    removed once the release is complete.
    """
    if isinstance(roots, RootPool):
        pool_id = roots.pool_id
        counts = roots.manifest["counts"]
        read_range = roots.iter_range
    else:
        roots = list(roots)
        if len({root["root_id"] for root in roots}) != len(roots):
            raise ValueError("A trace release cannot contain duplicate root ids")
        # Programmatic fixture inputs have no persisted pool identity.
        pool_id = None
        counts = {
            split: sum(root["split"] == split for root in roots)
            for split in ("train", "val")
        }

        def read_range(start, stop):
            return roots[start:stop]

    if not len(roots):
        raise ValueError("A trace release needs at least one root")
    shard_size = config.release.shard_size if shard_size is None else shard_size
    workers = config.release.workers if workers is None else workers
    if shard_size < 1 or workers < 1:
        raise ValueError("Shard size and workers must be positive")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    engine_path = _engine_path(engine) if sidecar_for_root is None else None
    engine_name = "Stockfish 17.1" if engine_path is not None else "stockfish"
    teacher = (32000, 246) if engine_path is not None else None
    if identity is None:
        identity = _identity_for(config, counts, engine_name)
    release_metadata = _release_metadata(identity)
    with ReleaseProgress(
        output_dir,
        release_metadata,
        roots=len(roots),
        shard_size=shard_size,
        pool_id=pool_id,
    ) as progress:
        stop = progress.shards if end_shard is None else end_shard
        if not 0 <= start_shard <= stop <= progress.shards:
            raise ValueError(
                f"Shard range [{start_shard}, {stop}) is outside [0, {progress.shards})"
            )
        for stage in output_dir.glob(".shard-*.tmp"):
            match = re.fullmatch(r"\.shard-(\d{6,})\.[0-9a-f]{32}\.tmp", stage.name)
            if match and start_shard <= int(match[1]) < stop and stage.is_dir():
                shutil.rmtree(stage)

        cache = _RootCache(output_dir)

        def group_for(index):
            start, end = progress.bounds(index)
            return sample_root_settings(read_range(start, end), config, config.seed)

        def register(index, rows, dropped):
            _sync_directory(output_dir)
            progress.register(index, rows, dropped)
            cache.clear_shard(index)

        def pending():
            for index in range(start_shard, stop):
                shard = output_dir / f"shard-{index:06d}"
                if progress.contains(index):
                    if not shard.is_dir():
                        raise FileNotFoundError(
                            f"Registered curation shard is missing: {shard}"
                        )
                    if pool_id is None:
                        _recover_shard(output_dir, index, group_for(index))
                    cache.clear_shard(index)
                    continue
                group = group_for(index)
                if shard.is_dir():
                    register(index, *_recover_shard(output_dir, index, group))
                    continue
                yield index, group

        run = {"failures": 0}
        failed_count = 0
        examples = []
        deferred = []

        def synthesize(groups):
            return _synthesize_groups(
                groups,
                config,
                engine_path,
                engine_name,
                teacher,
                sidecar_for_root,
                min(workers, (stop - start_shard) * shard_size),
                cache,
                run,
            )

        def publish_cached(index, group):
            records = []
            for root in group:
                record = cache.load(index, root)
                if record is None and cache.dropped(index, root) is None:
                    raise CollectionError(
                        f"Missing checkpoint for root {root['root_id']}"
                    )
                records.append(record)
            return _publish_shard(output_dir, index, group, records)

        # Loading checkpoints and compressing Parquet can otherwise starve
        # the engine workers while the coordinator publishes a completed shard.
        queued = deque()
        with ThreadPoolExecutor(max_workers=1) as publisher:

            def publish(index, group, records):
                if records is not None:
                    register(
                        index,
                        *_publish_shard(output_dir, index, group, records),
                    )
                    return
                while queued and (len(queued) >= 2 or queued[0][1].done()):
                    previous, future = queued.popleft()
                    register(previous, *future.result())
                queued.append((index, publisher.submit(publish_cached, index, group)))

            if start_shard < stop:
                for index, group, records, failures in synthesize(pending()):
                    if failures:
                        deferred.append(index)
                    else:
                        publish(index, group, records)
                if deferred:
                    for index, group, records, failures in synthesize(
                        (index, group_for(index)) for index in deferred
                    ):
                        if not failures:
                            publish(index, group, records)
                            continue
                        failed_count += len(failures)
                        for position, error in failures.items():
                            if len(examples) < 10:
                                examples.append(
                                    f"shard {index:06d} root {group[position]['root_id']} ({error})"
                                )
            for index, future in queued:
                register(index, *future.result())

        with _release_lock(output_dir):
            counts = progress.finalize()
            if not counts["pending"]:
                shutil.rmtree(cache.directory, ignore_errors=True)
        if failed_count:
            summary = "; ".join(examples)
            raise CollectionError(
                f"{failed_count} roots failed permanently; their shards stay "
                "unpublished and every collected root stays checkpointed for the "
                f"next run: {summary}"
            )
        return {
            **counts,
            "release": str(progress.release) if progress.release.exists() else None,
        }


def run_pipeline(config, roots, output, engine="stockfish"):
    """Curate traces from a prepared pool without modifying its records."""
    path = pool_path(roots).resolve()
    return produce_shards(
        RootPool(path) if path.suffix == ".parquet" else read_roots(path),
        output,
        config,
        start_shard=config.release.start_shard,
        end_shard=config.release.end_shard,
        engine=engine,
    )
