"""Read Lichess puzzle Parquet and use the position after its setup move."""

import hashlib
import json
import os
import random
import time
from decimal import Decimal
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, RepoFile, hf_hub_download

from pondera.chess import _rules as rules
from pondera.data.dataset import load_manifest, write_manifest
from pondera.data.roots.pool import CorpusError, _position_key, pool_path

PROBE_RATING_BUCKETS = (
    ("lt1400", 0, 1400),
    ("1400_1800", 1400, 1800),
    ("1800_2200", 1800, 2200),
    ("ge2200", 2200, 10**9),
)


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


def _validated_probe_row(row):
    """Validate a complete puzzle row and return (position_key, record) or None."""
    fen, moves_text, rating = row.get("FEN"), row.get("Moves"), row.get("Rating")
    if not isinstance(fen, str) or len(fen.split()) != 6:
        raise ValueError("FEN must have six fields")
    if not isinstance(moves_text, str):
        raise ValueError("Moves must be a string")
    moves = moves_text.split()
    if len(moves) < 2:
        return None
    if type(rating) is not int or rating < 0:
        raise ValueError("Rating must be a nonnegative integer")
    board = rules.Board(fen)
    if not board.is_valid():
        raise ValueError("Invalid setup position")
    board.push_uci(moves[0])
    if not board.has_legal_moves():
        return None
    position_key = _position_key(board.fen())
    for uci in moves[1:]:
        candidate = rules.Move.from_uci(uci)
        if not board.is_legal(candidate):
            raise ValueError(f"Illegal solution move {uci}")
        board.push(candidate)
    puzzle_id = row.get("PuzzleId")
    record = {
        "FEN": fen,
        "Moves": " ".join(moves),
        "Rating": rating,
    }
    if puzzle_id is not None:
        record["PuzzleId"] = str(puzzle_id)
    return position_key, record


def _bucket_index(rating, buckets):
    for index, (_, low, high) in enumerate(buckets):
        if low <= rating < high:
            return index
    return len(buckets) - 1


def _load_excluded_positions(exclude_pool):
    positions = set()
    if exclude_pool is None:
        return positions
    path = pool_path(exclude_pool)
    if path.suffix == ".parquet":
        with pq.ParquetFile(path) as table:
            for batch in table.iter_batches(columns=["position_key"]):
                positions.update(batch.column(0).to_pylist())
        return positions
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if "position_key" in row:
                positions.add(row["position_key"])
            elif "FEN" in row:
                positions.add(_position_key(row["FEN"]))
            elif "fen" in row:
                positions.add(_position_key(row["fen"]))
    return positions


def export_probe_puzzles(
    files,
    source,
    output,
    *,
    count=1024,
    seed=640,
    buckets=PROBE_RATING_BUCKETS,
    exclude_pool=None,
    local=False,
):
    """Export a deterministic stratified puzzle JSONL from the held-out tail."""
    if type(count) is not int or count < 1:
        raise ValueError("count must be a positive integer")
    started = time.monotonic()
    file_counts = []
    total = 0
    for path in files:
        with pq.ParquetFile(path) as shard:
            rows = shard.metadata.num_rows
        file_counts.append((path, rows))
        total += rows
    start_row = _cutoff(total, source.prefix_fraction)
    rng = random.Random(f"{seed}:probe-puzzles")
    reservoirs = [[] for _ in buckets]
    seen_per_bucket = [0] * len(buckets)
    seen_ids = set()
    seen_positions = _load_excluded_positions(exclude_pool)
    eligible = 0
    raw_offset = 0

    for path, _ in file_counts:
        with pq.ParquetFile(path) as shard:
            for batch in shard.iter_batches(
                batch_size=source.batch_size, use_threads=False
            ):
                batch_rows = batch.to_pylist()
                batch_len = len(batch_rows)
                if raw_offset + batch_len <= start_row:
                    for row in batch_rows:
                        position = _setup_position(row)
                        if position is not None:
                            seen_positions.add(position[0])
                        puzzle_id = row.get("PuzzleId")
                        if puzzle_id is not None:
                            seen_ids.add(str(puzzle_id))
                    raw_offset += batch_len
                    continue
                slice_start = max(0, start_row - raw_offset)
                for row in batch_rows[:slice_start]:
                    position = _setup_position(row)
                    if position is not None:
                        seen_positions.add(position[0])
                    puzzle_id = row.get("PuzzleId")
                    if puzzle_id is not None:
                        seen_ids.add(str(puzzle_id))
                for row in batch_rows[slice_start:]:
                    parsed = _validated_probe_row(row)
                    if parsed is None:
                        continue
                    position_key, record = parsed
                    puzzle_id = record.get("PuzzleId")
                    if position_key in seen_positions or (
                        puzzle_id is not None and puzzle_id in seen_ids
                    ):
                        continue
                    seen_positions.add(position_key)
                    if puzzle_id is not None:
                        seen_ids.add(puzzle_id)
                    eligible += 1
                    bucket = _bucket_index(record["Rating"], buckets)
                    seen_per_bucket[bucket] += 1
                    reservoir = reservoirs[bucket]
                    if len(reservoir) < count:
                        reservoir.append(record)
                    else:
                        slot = rng.randrange(seen_per_bucket[bucket])
                        if slot < count:
                            reservoir[slot] = record
                raw_offset += batch_len

    if eligible < count:
        raise CorpusError(
            f"Held-out puzzle tail has {eligible} eligible puzzles, fewer than requested {count}"
        )
    for reservoir in reservoirs:
        rng.shuffle(reservoir)

    # Interleave buckets round-robin so any prefix [:k] stays stratified.
    selected = []
    cursors = [0] * len(buckets)
    while len(selected) < count:
        progressed = False
        for bucket in range(len(buckets)):
            if len(selected) == count:
                break
            if cursors[bucket] < len(reservoirs[bucket]):
                selected.append(reservoirs[bucket][cursors[bucket]])
                cursors[bucket] += 1
                progressed = True
        if not progressed:
            break

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(row) + "\n" for row in selected))
    os.replace(temporary, output)
    return {
        "output": str(output),
        "count": len(selected),
        "seed": seed,
        "prefix_fraction": source.prefix_fraction,
        "tail_start_row": start_row,
        "raw_rows_available": total,
        "eligible_tail_puzzles": eligible,
        "bucket_counts": {
            name: cursors[index] for index, (name, _, _) in enumerate(buckets)
        },
        "revision": None if local else source.revision,
        "elapsed_seconds": time.monotonic() - started,
    }
