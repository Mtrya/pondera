"""Shared recipe for root preparation, trace curation, and merged encoding."""

import math
import re
import tomllib
import urllib.parse
from dataclasses import dataclass
from pathlib import Path

from pondera.chess.vocabulary import CHESS_VOCAB_SIZE

DEFAULT_CONFIG_PATH = Path("configs/data.toml")
PRESENTATION_NAMES = ("zero", "full", "random")
TRAVERSAL_MODES = (
    "full_id",
    "sparse_id",
    "deepest_full",
    "deepest_narrow",
    "focused_rounds",
    "focused_interleaved",
    "focused_per_move",
)
FAITHFUL_MODES = tuple(
    (name, 1.0 if name == "full_id" else 0.0) for name in sorted(TRAVERSAL_MODES)
)


def _integer(section, name, value, minimum=None):
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"[{section}] {name} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"[{section}] {name} must be at least {minimum}")
    return value


def _probability(section, name, value):
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"[{section}] {name} must be a number")
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"[{section}] {name} must lie in [0, 1]")
    return value


def _distribution(section, name, value, key_parser):
    if isinstance(value, (int, str)) and not isinstance(value, bool):
        value = {value: 1.0}
    if not isinstance(value, dict) or not value:
        raise ValueError(f"[{section}] {name} must be a value or a nonempty table")
    result = {}
    for raw_key, probability in value.items():
        key = key_parser(raw_key)
        if key in result:
            raise ValueError(f"[{section}] {name} repeats a key")
        result[key] = _probability(section, f"{name}.{raw_key}", probability)
    if not math.isclose(sum(result.values()), 1.0, abs_tol=1e-9):
        raise ValueError(f"[{section}] {name} probabilities must sum to 1")
    return tuple(sorted(result.items(), key=lambda item: str(item[0])))


def _joint_distribution(value):
    if not isinstance(value, list) or not value:
        raise ValueError("[search] joint must be a nonempty array of tables")
    result = {}
    for entry in value:
        entry = _table(entry, "search.joint", {"width", "depth", "probability"})
        width = entry["width"]
        if width != "full":
            width = _integer("search.joint", "width", width, 1)
        depth = _integer("search.joint", "depth", entry["depth"], 1)
        outcome = (width, depth)
        if outcome in result:
            raise ValueError("[search] joint repeats a width/depth pair")
        result[outcome] = _probability(
            "search.joint", "probability", entry["probability"]
        )
    if not math.isclose(sum(result.values()), 1.0, rel_tol=0, abs_tol=1e-9):
        raise ValueError("[search] joint probabilities must sum to 1")
    return tuple(sorted(result.items(), key=lambda item: (str(item[0][0]), item[0][1])))


def _probability_range(section, name, value, *, strict=False):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"[{section}] {name} must be a [min, max] pair")
    low = _probability(section, f"{name}[0]", value[0])
    high = _probability(section, f"{name}[1]", value[1])
    if (low >= high) if strict else (low > high):
        raise ValueError(f"[{section}] {name} interval is invalid")
    return (low, high)


def _int_range(section, name, value, minimum=1):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"[{section}] {name} must be a [min, max] pair")
    low = _integer(section, f"{name}[0]", value[0], minimum)
    high = _integer(section, f"{name}[1]", value[1], low)
    return (low, high)


def _presentation_key(value):
    if value not in PRESENTATION_NAMES:
        raise ValueError(f"presentation must be one of {PRESENTATION_NAMES}")
    return value


def _traversal_mode_key(value):
    if value not in TRAVERSAL_MODES:
        raise ValueError(f"traversal mode must be one of {TRAVERSAL_MODES}")
    return value


def parse_traversal_modes(values):
    return _distribution("synthesis.traversal", "modes", values, _traversal_mode_key)


@dataclass(frozen=True)
class PgnSourceConfig:
    name: str
    kind: str
    url: str
    sha256: str
    limit_games: int | None


@dataclass(frozen=True)
class PuzzleSourceConfig:
    name: str
    kind: str
    repo_id: str
    revision: str
    prefix_fraction: float
    batch_size: int


@dataclass(frozen=True)
class RootsConfig:
    validation_count: int
    workers: int


@dataclass(frozen=True)
class SearchConfig:
    hash_mb: int
    timeout_seconds: int
    syzygy_path: str | None
    syzygy_probe_limit: int


@dataclass(frozen=True)
class TraversalConfig:
    modes: tuple = FAITHFUL_MODES
    sparse_extra_rounds: tuple[int, int] = (1, 3)
    narrow_candidates: tuple[int, int] = (2, 4)
    focused_candidates: tuple[int, int] = (2, 3)
    focused_rounds: tuple[int, int] = (2, 3)

    def as_dict(self):
        return {
            "modes": dict(self.modes),
            "sparse_extra_rounds": list(self.sparse_extra_rounds),
            "narrow_candidates": list(self.narrow_candidates),
            "focused_candidates": list(self.focused_candidates),
            "focused_rounds": list(self.focused_rounds),
        }


@dataclass(frozen=True)
class ReorderConfig:
    probability: float = 0.0

    def as_dict(self):
        return {"probability": self.probability}


@dataclass(frozen=True)
class RefutedConfig:
    drop_all: float = 0.0
    keep_all: float = 1.0
    partial_keep_range: tuple[float, float] = (0.2, 0.8)

    def as_dict(self):
        return {
            "drop_all": self.drop_all,
            "keep_all": self.keep_all,
            "partial_keep_range": list(self.partial_keep_range),
        }


@dataclass(frozen=True)
class BoardConfig:
    omit_all: float = 0.0
    descent_hazard: float = 0.15
    frontier_p: float = 0.5

    def as_dict(self):
        return {
            "omit_all": self.omit_all,
            "descent_hazard": self.descent_hazard,
            "frontier_p": self.frontier_p,
        }


@dataclass(frozen=True)
class SynthesisConfig:
    claim_draw: bool
    random_cut_range: tuple[float, float]
    traversal: TraversalConfig = TraversalConfig()
    reorder: ReorderConfig = ReorderConfig()
    refuted: RefutedConfig = RefutedConfig()
    board: BoardConfig = BoardConfig()


@dataclass(frozen=True)
class ReleaseConfig:
    shard_size: int
    workers: int
    start_shard: int
    end_shard: int | None


@dataclass(frozen=True)
class SamplingConfig:
    joint: tuple
    presentations: tuple

    def identity(self):
        return {
            "joint": [
                {"width": width, "depth": depth, "probability": probability}
                for (width, depth), probability in self.joint
            ],
            "presentations": dict(self.presentations),
        }


@dataclass(frozen=True)
class MergeConfig:
    vocab_size: int
    fit_split: str
    holdout_fraction: float
    max_roots: int | None
    min_count: int
    per_length_limit: int
    selection_stride: int
    block: int | None
    max_rounds: int
    top: int
    batch_size: int
    workers: int


@dataclass(frozen=True)
class DataConfig:
    seed: int
    sources: tuple
    roots: RootsConfig
    search: SearchConfig
    synthesis: SynthesisConfig
    release: ReleaseConfig
    sampling: SamplingConfig
    merge: MergeConfig
    max_document_tokens: int = 131_072

    def search_dict(self):
        return {
            "hash_mb": self.search.hash_mb,
            "timeout_seconds": self.search.timeout_seconds,
            "syzygy_probe_limit": (
                self.search.syzygy_probe_limit if self.search.syzygy_path else 0
            ),
        }

    def board_dict(self):
        return self.synthesis.board.as_dict()

    def presentation_dict(self):
        probabilities = dict(self.sampling.presentations)
        return {
            "zero": probabilities.get("zero", 0.0),
            "full": probabilities.get("full", 0.0),
            "random": probabilities.get("random", 0.0),
            "last_root": 0.0,
            "random_cut_range": list(self.synthesis.random_cut_range),
        }

    def synthesis_dict(self):
        return {
            "claim_draw": self.synthesis.claim_draw,
            "traversal": self.synthesis.traversal.as_dict(),
            "reorder": self.synthesis.reorder.as_dict(),
            "refuted": self.synthesis.refuted.as_dict(),
            "board": self.synthesis.board.as_dict(),
        }


def parse_recipe(values):
    values = _table(values, "recipe", {"joint", "presentations"})
    return SamplingConfig(
        joint=_joint_distribution(values["joint"]),
        presentations=_distribution(
            "recipe", "presentations", values["presentations"], _presentation_key
        ),
    )


def _table(values, name, required, optional=()):
    if not isinstance(values, dict):
        raise ValueError(f"[{name}] must be a table")
    unknown = set(values) - set(required) - set(optional)
    if unknown:
        raise ValueError(f"Unknown config key in [{name}]: {sorted(unknown)[0]}")
    missing = set(required) - set(values)
    if missing:
        raise ValueError(f"Missing config key in [{name}]: {sorted(missing)[0]}")
    return values


def _sources(values):
    if not isinstance(values, dict) or not values:
        raise ValueError("[sources] must contain named source tables")
    sources = []
    for name, raw in values.items():
        section = f"sources.{name}"
        if not isinstance(raw, dict):
            raise ValueError(f"[{section}] must be a table")
        kind = raw.get("kind")
        if kind == "pgn":
            raw = _table(raw, section, {"kind", "url", "sha256"}, {"limit_games"})
        elif kind == "lichess_puzzles":
            raw = _table(
                raw,
                section,
                {"kind", "repo_id", "revision", "prefix_fraction", "batch_size"},
            )
        else:
            raise ValueError(f"Unknown source kind in [{section}]: {kind}")
        if kind == "pgn":
            url, digest = raw["url"], raw["sha256"]
            if (
                not isinstance(url, str)
                or urllib.parse.urlsplit(url).scheme not in {"https", "http", "file"}
                or not Path(urllib.parse.urlsplit(url).path).name
            ):
                raise ValueError(
                    f"[{section}] url must identify a downloadable archive"
                )
            if (
                not isinstance(digest, str)
                or re.fullmatch(r"[0-9a-fA-F]{64}", digest) is None
            ):
                raise ValueError(f"[{section}] sha256 must be a SHA256 digest")
            source = PgnSourceConfig(
                name,
                kind,
                url,
                digest.lower(),
                _integer(section, "limit_games", raw["limit_games"], 1)
                if "limit_games" in raw
                else None,
            )
        else:
            repo_id, revision = raw["repo_id"], raw["revision"]
            if not isinstance(repo_id, str) or not repo_id:
                raise ValueError(f"[{section}] repo_id must be a nonempty string")
            if (
                not isinstance(revision, str)
                or re.fullmatch(r"[0-9a-fA-F]{40}", revision) is None
            ):
                raise ValueError(
                    f"[{section}] revision must be an immutable Hub commit"
                )
            fraction = _probability(section, "prefix_fraction", raw["prefix_fraction"])
            if not fraction:
                raise ValueError(f"[{section}] prefix_fraction must be positive")
            source = PuzzleSourceConfig(
                name,
                kind,
                repo_id,
                revision.lower(),
                fraction,
                _integer(section, "batch_size", raw["batch_size"], 1),
            )
        sources.append(source)
    if len({source.kind for source in sources}) != len(sources):
        raise ValueError("[sources] needs at most one archive and one puzzle dataset")
    return tuple(sources)


def load_config(path=DEFAULT_CONFIG_PATH):
    path = Path(path)
    with path.open("rb") as handle:
        values = tomllib.load(handle)
    allowed = {
        "seed",
        "sources",
        "roots",
        "search",
        "synthesis",
        "release",
        "merge",
        "max_document_tokens",
    }
    if set(values) - allowed:
        raise ValueError(f"Unknown config section: {sorted(set(values) - allowed)[0]}")
    for section in allowed - {"seed", "max_document_tokens"}:
        if section not in values:
            raise ValueError(f"Missing config section: [{section}]")
    seed = _integer("seed", "seed", values.get("seed", 640))

    sources = _sources(values["sources"])
    roots = _table(values["roots"], "roots", {"validation_count", "workers"})
    roots = RootsConfig(
        _integer("roots", "validation_count", roots["validation_count"], 0),
        _integer("roots", "workers", roots["workers"], 1),
    )

    search = _table(
        values["search"],
        "search",
        {"hash_mb", "timeout_seconds", "joint"},
        {"syzygy_path", "syzygy_probe_limit"},
    )
    hash_mb = _integer("search", "hash_mb", search["hash_mb"], 1)
    timeout = _integer("search", "timeout_seconds", search["timeout_seconds"], 1)
    joint = _joint_distribution(search["joint"])
    syzygy_path = search.get("syzygy_path")
    if syzygy_path is not None and not isinstance(syzygy_path, str):
        raise ValueError("[search] syzygy_path must be a path string")
    syzygy_path = syzygy_path or None
    probe_limit = _integer(
        "search", "syzygy_probe_limit", search.get("syzygy_probe_limit", 7), 1
    )
    if probe_limit > 7:
        raise ValueError("[search] syzygy_probe_limit must be at most 7")

    synthesis = _table(
        values["synthesis"],
        "synthesis",
        {
            "claim_draw",
            "presentations",
            "random_cut_range",
            "traversal",
            "reorder",
            "refuted",
            "board",
        },
    )
    if not isinstance(synthesis["claim_draw"], bool):
        raise ValueError("[synthesis] claim_draw must be a boolean")
    presentations = _distribution(
        "synthesis", "presentations", synthesis["presentations"], _presentation_key
    )
    random_cut_range = _probability_range(
        "synthesis", "random_cut_range", synthesis["random_cut_range"], strict=True
    )

    traversal_raw = _table(
        synthesis["traversal"],
        "synthesis.traversal",
        {
            "modes",
            "sparse_extra_rounds",
            "narrow_candidates",
            "focused_candidates",
            "focused_rounds",
        },
    )
    traversal = TraversalConfig(
        modes=parse_traversal_modes(traversal_raw["modes"]),
        sparse_extra_rounds=_int_range(
            "synthesis.traversal",
            "sparse_extra_rounds",
            traversal_raw["sparse_extra_rounds"],
            1,
        ),
        narrow_candidates=_int_range(
            "synthesis.traversal",
            "narrow_candidates",
            traversal_raw["narrow_candidates"],
            2,
        ),
        focused_candidates=_int_range(
            "synthesis.traversal",
            "focused_candidates",
            traversal_raw["focused_candidates"],
            2,
        ),
        focused_rounds=_int_range(
            "synthesis.traversal",
            "focused_rounds",
            traversal_raw["focused_rounds"],
            2,
        ),
    )

    reorder_raw = _table(synthesis["reorder"], "synthesis.reorder", {"probability"})
    reorder = ReorderConfig(
        probability=_probability(
            "synthesis.reorder", "probability", reorder_raw["probability"]
        )
    )

    refuted_raw = _table(
        synthesis["refuted"],
        "synthesis.refuted",
        {"drop_all", "keep_all", "partial_keep_range"},
    )
    drop_all = _probability("synthesis.refuted", "drop_all", refuted_raw["drop_all"])
    keep_all = _probability("synthesis.refuted", "keep_all", refuted_raw["keep_all"])
    if drop_all + keep_all > 1.0 + 1e-9:
        raise ValueError("[synthesis.refuted] drop_all + keep_all must not exceed 1")
    refuted = RefutedConfig(
        drop_all=drop_all,
        keep_all=keep_all,
        partial_keep_range=_probability_range(
            "synthesis.refuted",
            "partial_keep_range",
            refuted_raw["partial_keep_range"],
        ),
    )

    board_raw = _table(
        synthesis["board"],
        "synthesis.board",
        {"omit_all", "descent_hazard", "frontier_p"},
    )
    board = BoardConfig(
        omit_all=_probability("synthesis.board", "omit_all", board_raw["omit_all"]),
        descent_hazard=_probability(
            "synthesis.board", "descent_hazard", board_raw["descent_hazard"]
        ),
        frontier_p=_probability(
            "synthesis.board", "frontier_p", board_raw["frontier_p"]
        ),
    )

    synthesis = SynthesisConfig(
        claim_draw=synthesis["claim_draw"],
        random_cut_range=random_cut_range,
        traversal=traversal,
        reorder=reorder,
        refuted=refuted,
        board=board,
    )

    release = _table(
        values["release"],
        "release",
        {"shard_size", "workers", "start_shard"},
        {"end_shard"},
    )
    shard_size = _integer("release", "shard_size", release["shard_size"], 1)
    workers = _integer("release", "workers", release["workers"], 1)
    start_shard = _integer("release", "start_shard", release["start_shard"], 0)
    end_shard = release.get("end_shard")
    if end_shard is not None:
        end_shard = _integer("release", "end_shard", end_shard, start_shard + 1)
    release = ReleaseConfig(shard_size, workers, start_shard, end_shard)
    search = SearchConfig(hash_mb, timeout, syzygy_path, probe_limit)
    sampling = SamplingConfig(joint, presentations)

    merge = _table(
        values["merge"],
        "merge",
        {
            "vocab_size",
            "fit_split",
            "holdout_fraction",
            "min_count",
            "per_length_limit",
            "selection_stride",
            "max_rounds",
            "top",
            "batch_size",
        },
        {"max_roots", "block", "workers"},
    )
    fit_split = merge["fit_split"]
    if fit_split not in {"all", "train", "val"}:
        raise ValueError("[merge] fit_split must be all, train, or val")
    holdout = _probability("merge", "holdout_fraction", merge["holdout_fraction"])
    if holdout == 1:
        raise ValueError("[merge] holdout_fraction must be less than one")
    vocab_size = _integer("merge", "vocab_size", merge["vocab_size"], CHESS_VOCAB_SIZE)
    if vocab_size > 65535:
        raise ValueError("[merge] vocab_size must fit the uint16 packed layout")
    merge = MergeConfig(
        vocab_size,
        fit_split,
        holdout,
        _integer("merge", "max_roots", merge["max_roots"], 1)
        if "max_roots" in merge
        else None,
        _integer("merge", "min_count", merge["min_count"], 1),
        _integer("merge", "per_length_limit", merge["per_length_limit"], 1),
        _integer("merge", "selection_stride", merge["selection_stride"], 1),
        _integer("merge", "block", merge["block"], 1) if "block" in merge else None,
        _integer("merge", "max_rounds", merge["max_rounds"], 1),
        _integer("merge", "top", merge["top"], 0),
        _integer("merge", "batch_size", merge["batch_size"], 1),
        _integer("merge", "workers", merge.get("workers", 1), 1),
    )
    cap = _integer(
        "data", "max_document_tokens", values.get("max_document_tokens", 131_072), 1
    )
    return DataConfig(
        seed, sources, roots, search, synthesis, release, sampling, merge, cap
    )
