"""Read Lichess puzzle Parquet and use the position after its setup move."""

import hashlib
import time
from decimal import Decimal
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, RepoFile, hf_hub_download

from pondera.chess import _rules as rules
from pondera.data.dataset import load_manifest, write_manifest
from pondera.data.roots.pool import CorpusError, _position_key


def _sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def parquet_files(source, cache, *, local=None, offline=False):
    if local is not None:
        local = Path(local)
        if local.is_file():
            return [local]
        files = sorted(local.rglob("*.parquet"))
    else:
        cache = Path(cache)
        inventory_path = cache / f"{source.revision}.parquet.json"
        identity = {"repo_id": source.repo_id, "revision": source.revision}
        if offline:
            inventory = load_manifest(inventory_path)
            if any(inventory.get(key) != value for key, value in identity.items()):
                raise FileNotFoundError(
                    f"Stage the pinned puzzle files before running offline: {inventory_path}"
                )
            expected = inventory["files"]
        else:
            expected = {
                entry.path: entry.lfs.sha256 if entry.lfs is not None else None
                for entry in HfApi().list_repo_tree(
                    source.repo_id,
                    path_in_repo="data",
                    recursive=True,
                    repo_type="dataset",
                    revision=source.revision,
                )
                if isinstance(entry, RepoFile) and entry.path.endswith(".parquet")
            }
        names = sorted(expected)
        files = [
            Path(
                hf_hub_download(
                    source.repo_id,
                    name,
                    repo_type="dataset",
                    revision=source.revision,
                    cache_dir=cache,
                    local_files_only=offline,
                )
            )
            for name in names
        ]
        fingerprints = {
            name: _sha256(path) for name, path in zip(names, files, strict=True)
        }
        for name, digest in fingerprints.items():
            if expected[name] is not None and digest != expected[name]:
                raise CorpusError(f"Puzzle file has a different digest: {name}")
        if not offline and files:
            write_manifest(inventory_path, {**identity, "files": fingerprints})
    if not files:
        raise FileNotFoundError(f"No puzzle Parquet files for {source.name}")
    return files


def _setup_position(row):
    fen, moves = row["FEN"], row["Moves"]
    if not isinstance(fen, str) or len(fen.split()) != 6:
        raise ValueError("FEN must have six fields")
    if not isinstance(moves, str) or not (moves := moves.split(maxsplit=1)):
        raise ValueError("Moves must include the setup move")
    board = rules.Board(fen)
    if not board.is_valid():
        raise ValueError("Invalid setup position")
    board.push_uci(moves[0])
    if board.has_legal_moves():
        return _position_key(board.fen()), board.halfmove_clock, board.fullmove_number
    return None


def _cutoff(rows, fraction):
    return int(rows * Decimal(str(fraction)))


def collect(files, source, index, *, local=False):
    """Count the raw prefix before testing eligibility or deduplicating."""
    started = time.monotonic()
    total = 0
    for path in files:
        with pq.ParquetFile(path) as shard:
            total += shard.metadata.num_rows
    limit = _cutoff(total, source.prefix_fraction)
    counts = dict(
        raw_rows=0,
        terminal=0,
        duplicates_within_source=0,
        duplicates_elite=0,
        retained=0,
    )
    for path in files:
        if counts["raw_rows"] == limit:
            break
        ordinal = 0
        with pq.ParquetFile(path) as shard:
            for batch in shard.iter_batches(
                batch_size=source.batch_size, use_threads=False
            ):
                remaining = limit - counts["raw_rows"]
                for row in batch.slice(0, remaining).to_pylist():
                    try:
                        position = _setup_position(row)
                        outcome = (
                            "terminal"
                            if position is None
                            else index.add_puzzle(*position, row)
                        )
                    except (KeyError, TypeError, ValueError) as error:
                        raise CorpusError(
                            f"{path}: raw row {ordinal} (zero-based): {error}"
                        ) from error
                    counts[outcome] += 1
                    counts["raw_rows"] += 1
                    ordinal += 1
                if counts["raw_rows"] == limit:
                    break

    return {
        "kind": source.kind,
        "provenance": {
            "kind": source.kind,
            "repo_id": source.repo_id,
            "revision": None if local else source.revision,
            "root_after_moves": 1,
            "repetition_is_assumed": True,
        },
        "prefix_fraction": source.prefix_fraction,
        "raw_rows_available": total,
        **counts,
        "elapsed_seconds": time.monotonic() - started,
    }
