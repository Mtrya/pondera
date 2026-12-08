"""Fit a trace dictionary and encode stored base atoms directly to memory maps."""

import fcntl
import json
import multiprocessing
import os
import shutil
import time
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, closing, contextmanager
from dataclasses import asdict
from itertools import islice
from pathlib import Path
from uuid import uuid4

import numpy as np

from pondera.chess.codec import encode_root_board
from pondera.chess.merge import MergeDictionary
from pondera.chess.vocabulary import CHESS_TOKENIZER_VERSION, CHESS_VOCAB_SIZE
from pondera.data.dataset import (
    iter_atom_batches,
    load_manifest,
    open_trace_shard,
    parquet_sources,
    read_release,
    row_presentation,
    write_manifest,
)
from pondera.data.packing import PACKED_FORMAT_VERSION, PRESENTATION_CODES, SPLIT_CODES
from pondera.data.trace import TRACE_GRAMMAR_VERSION
from pondera.data.trace_encoding import (
    MERGE_BOUNDARIES,
    TraceEncoder,
    validate_trace_dictionary,
)

CHECKPOINT_SHARDS = 64


def merge_and_encode(
    source, output, config, *, max_document_tokens=131_072, dictionary=None
):
    """Fit the configured total vocabulary size, then encode the complete dataset.

    Corpus sampling and optional holdout affect vocabulary fitting only.
    The output keeps all source rows and their training split membership.
    A supplied dictionary skips the fit and is validated against the flat
    composite-token contract before encoding.
    """
    from pondera.data.merge_profile import peak_rss_bytes, render_report

    output = Path(output)
    started = time.monotonic()
    settings = asdict(config)
    options = {
        key: value
        for key, value in settings.items()
        if key not in {"vocab_size", "batch_size"}
    }

    def write_profile(dataset, summary):
        profile = dataset / "profile"
        profile.mkdir(exist_ok=True)
        document["settings"] = settings
        document["timing"]["encoding_seconds"] = summary["seconds"]
        document["timing"]["workflow_seconds"] = time.monotonic() - started
        document["timing"]["workflow_peak_rss_bytes"] = peak_rss_bytes()
        write_manifest(profile / "curve.json", document, durable=True)
        with (profile / "profile.md").open("w", encoding="utf-8") as handle:
            handle.write(render_report(document))
            handle.flush()
            os.fsync(handle.fileno())
        _sync_directory(profile)

    with _encoding_lock(output):
        if dictionary is None:
            document, dictionary = _fitted_dictionary(
                checkpoint_path(output), source, config.vocab_size, settings, options
            )
        else:
            validate_trace_dictionary(dictionary)
            write_profile = None
        summary = _encode_dataset(
            source,
            output,
            dictionary,
            config.batch_size,
            config.workers,
            max_document_tokens,
            write_profile,
        )
    return {**summary, "workflow_seconds": time.monotonic() - started}


def load_dictionary(path):
    """Read a fitted dictionary (a fit checkpoint or saved copy) for reuse."""
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    entries = record.get("entries") if isinstance(record, dict) else None
    if not isinstance(entries, list) or not all(
        isinstance(entry, list) and all(isinstance(value, int) for value in entry)
        for entry in entries
    ):
        raise ValueError(f"Dictionary file has no integer merge entries: {path}")
    dictionary = MergeDictionary([tuple(entry) for entry in entries])
    validate_trace_dictionary(dictionary)
    return dictionary


def checkpoint_path(output):
    """Where a completed vocabulary fit is recorded beside its output."""
    return Path(output).parent / f"{Path(output).name}.fit-checkpoint.json"


def _source_key(source, manifest, sources):
    if dataset_id := manifest.get("dataset_id"):
        return {"dataset_id": dataset_id}
    files = []
    for path, _, _ in sources:
        stats = path.stat()
        files.append([str(path.relative_to(source)), stats.st_size, stats.st_mtime_ns])
    return {"path": str(source.resolve()), "files": files}


def _fitted_dictionary(checkpoint, source, vocab_size, settings, options):
    """Load a previous fit from its checkpoint, or run the fit and record it.

    Fitting costs hours at production scale while encoding can fail on
    transient storage or memory errors, so the fitted dictionary and its
    profile document persist next to the output before encoding starts. A
    checkpoint authorizes skipping the fit only when its source and every
    fitting-relevant setting match; worker counts and the encoding batch size
    do not change fit results.
    """
    fitting = {
        key: value
        for key, value in settings.items()
        if key not in {"batch_size", "workers"}
    }
    fitting["merge_boundaries"] = MERGE_BOUNDARIES
    fitting["input"] = "stored_atoms_in_release_order"
    source = Path(source).resolve()
    manifest = read_release(source)
    fitting["source"] = _source_key(source, manifest, parquet_sources(source, manifest))
    if checkpoint.exists():
        record = json.loads(checkpoint.read_text())
        if record.get("settings") != fitting:
            raise ValueError(
                f"Fit checkpoint settings differ from the config: {checkpoint}"
            )
        dictionary = MergeDictionary(record["entries"])
        validate_trace_dictionary(dictionary)
        return record["document"], dictionary
    from pondera.data.merge_profile import build_profile

    document, dictionaries = build_profile(
        [source], [vocab_size], measure=False, **options
    )
    dictionary = dictionaries[vocab_size]
    record = {
        "settings": fitting,
        "document": document,
        "entries": [list(entry) for entry in dictionary.entries],
    }
    write_manifest(checkpoint, record, durable=True)
    _sync_directory(checkpoint.parent)
    return document, dictionary


def _encode_shard(encoder, path, expected_rows, batch_size, pending_path):
    columns = ["fen", "repetition", "synthesis", "split"]
    offsets, splits, presentations = [0], [], []
    base_atoms = trace_tokens = 0
    with (
        open_trace_shard(path, expected_rows, columns) as file,
        pending_path.open("wb") as stream,
    ):
        for rows, atom_ids in iter_atom_batches(file, columns, batch_size):
            for row, atoms in zip(rows, atom_ids, strict=True):
                label = row["split"]
                if label not in SPLIT_CODES:
                    raise ValueError(f"Unknown dataset split in {path}: {label}")
                trace = encoder.encode(atoms)
                board = encode_root_board(row["fen"], row["repetition"])
                stream.write(board.astype(np.uint16).tobytes())
                stream.write(trace.astype(np.uint16).tobytes())
                offsets.append(offsets[-1] + len(board) + len(trace))
                splits.append(SPLIT_CODES[label])
                presentations.append(PRESENTATION_CODES[row_presentation(row)])
                base_atoms += len(atoms)
                trace_tokens += len(trace)
        if len(splits) != file.metadata.num_rows:
            raise ValueError(f"Encoded row count differs from Parquet metadata: {path}")
    return (
        pending_path,
        np.asarray(offsets[1:], dtype=np.int64),
        bytes(splits),
        bytes(presentations),
        base_atoms,
        trace_tokens,
    )


_TOKENIZE_ENCODER = None


def _tokenize_pool_init(entries):
    global _TOKENIZE_ENCODER
    _TOKENIZE_ENCODER = TraceEncoder(MergeDictionary(entries))


def _tokenize_task(task):
    return _encode_shard(_TOKENIZE_ENCODER, *task)


def _encoded_shards(tasks, workers, dictionary):
    if workers == 1:
        encoder = TraceEncoder(dictionary)
        for task in tasks:
            yield _encode_shard(encoder, *task)
        return
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_tokenize_pool_init,
        initargs=(dictionary.entries,),
    ) as pool:
        pending = deque(
            pool.submit(_tokenize_task, task) for task in islice(tasks, 2 * workers)
        )
        while pending:
            yield pending.popleft().result()
            task = next(tasks, None)
            if task is not None:
                pending.append(pool.submit(_tokenize_task, task))


@contextmanager
def _encoding_lock(output):
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.with_name(f".{output.name}.encode.lock")
    with lock.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if output.exists():
            raise FileExistsError(output)
        yield


def encode_dataset(
    source,
    output,
    dictionary=MergeDictionary(),
    *,
    batch_size=128,
    workers=1,
    max_document_tokens=131_072,
):
    """Encode curated atoms into an atomically published packed directory."""
    output = Path(output)
    with _encoding_lock(output):
        return _encode_dataset(
            source,
            output,
            dictionary,
            batch_size,
            workers,
            max_document_tokens,
        )


def _encode_dataset(
    source, output, dictionary, batch_size, workers, cap, write_profile=None
):
    if batch_size < 1 or workers < 1 or cap < 1:
        raise ValueError("Batch size, workers, and document cap must be positive")
    validate_trace_dictionary(dictionary)
    vocabulary = CHESS_VOCAB_SIZE + len(dictionary)
    if vocabulary > np.iinfo(np.uint16).max:
        raise ValueError("The uint16 layout needs vocabulary size below 65536")
    source = Path(source)
    manifest = read_release(source)
    grammar_version = TRACE_GRAMMAR_VERSION
    if manifest:
        if manifest.get("grammar_version") != TRACE_GRAMMAR_VERSION:
            raise ValueError(f"Unsupported grammar_version in {source}")
        if manifest.get("tokenizer_version") != CHESS_TOKENIZER_VERSION:
            raise ValueError(f"Unsupported tokenizer_version in {source}")
    started = time.monotonic()
    workspace = output.with_name(f".{output.name}.encoding")
    dataset = workspace / "packed"
    marker = workspace / "progress.json"
    sources = list(parquet_sources(source, manifest))
    identity = {
        "format_version": PACKED_FORMAT_VERSION,
        "source": _source_key(source, manifest, sources),
        "grammar_version": grammar_version,
        "tokenizer_version": CHESS_TOKENIZER_VERSION,
        "merge_boundaries": MERGE_BOUNDARIES,
        "merge_entries": [list(entry) for entry in dictionary.entries],
    }
    if marker.exists():
        saved = load_manifest(marker)
        if saved["identity"] != identity:
            raise ValueError(
                f"Encoding workspace belongs to a different source or dictionary: {workspace}"
            )
        progress = saved["progress"]
    else:
        dataset.mkdir(parents=True, exist_ok=True)
        progress = dict(shards=0, documents=0, tokens=0, base_atoms=0, trace_tokens=0)
    reused = progress["shards"]
    if reused > len(sources):
        raise ValueError(
            f"Encoding progress exceeds the source shard count: {workspace}"
        )
    pending = workspace / ".pending"
    if pending.exists():
        shutil.rmtree(pending)
    pending.mkdir()
    tasks = (
        (path.resolve(), expected, batch_size, pending / f"{uuid4().hex}.u16")
        for path, expected, _ in islice(sources, reused, None)
    )
    _append_shards(dataset, marker, identity, progress, tasks, workers, dictionary)
    if not progress["documents"]:
        raise ValueError("No documents to encode")
    metadata = {
        **identity,
        "source": str(source),
        "source_dataset_id": manifest.get("dataset_id") or uuid4().hex,
        "vocabulary": vocabulary,
        "max_document_tokens": cap,
        "documents": progress["documents"],
        "tokens": progress["tokens"],
    }
    summary = _packed_summary(dataset, metadata, progress)
    summary.update(reused_shards=reused, seconds=time.monotonic() - started)
    write_manifest(dataset / "packing.json", metadata, durable=True)
    write_manifest(dataset / "stats.json", summary, durable=True)
    if write_profile is not None:
        write_profile(dataset, summary)
    _sync_directory(dataset)
    dataset.rename(output)
    _sync_directory(output.parent)
    shutil.rmtree(workspace)
    return {**summary, "output": str(output)}


def _sync_directory(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _commit_encoding(marker, identity, progress, files):
    for handle in files:
        handle.flush()
        os.fsync(handle.fileno())
    # The cursor advances only after all four array files are durable.
    _sync_directory(marker.parent / "packed")
    write_manifest(marker, {"identity": identity, "progress": progress}, durable=True)
    _sync_directory(marker.parent)


def _append_shards(dataset, marker, identity, progress, tasks, workers, dictionary):
    rows, position = progress["documents"], progress["tokens"]
    files_and_sizes = {
        "tokens.u16": position * 2,
        "offsets.i64": 8 * (rows + 1),
        "split.u8": rows,
        "presentation.u8": rows,
    }
    with ExitStack() as stack:
        files = []
        for name, size in files_and_sizes.items():
            path = dataset / name
            if marker.exists():
                handle = stack.enter_context(path.open("r+b"))
                if handle.seek(0, os.SEEK_END) < size:
                    raise ValueError(
                        f"Packed array is shorter than its committed prefix: {path}"
                    )
                handle.truncate(size)
                handle.seek(size)
            else:
                handle = stack.enter_context(path.open("wb"))
            files.append(handle)
        tokens, offsets, splits, presentations = files
        if not marker.exists():
            _sync_directory(marker.parent.parent)
            offsets.write(np.zeros(1, dtype=np.int64).tobytes())
            _commit_encoding(marker, identity, progress, files)
        encoded = stack.enter_context(
            closing(_encoded_shards(tasks, workers, dictionary))
        )
        for (
            pending_path,
            boundaries,
            labels,
            modes,
            base_atoms,
            trace_tokens,
        ) in encoded:
            with pending_path.open("rb") as stream:
                shutil.copyfileobj(stream, tokens)
            offsets.write((boundaries + position).tobytes())
            splits.write(labels)
            presentations.write(modes)
            pending_path.unlink()
            position = tokens.tell() // 2
            progress["shards"] += 1
            progress["documents"] += len(labels)
            progress["tokens"] = position
            progress["base_atoms"] += base_atoms
            progress["trace_tokens"] += trace_tokens
            if progress["shards"] % CHECKPOINT_SHARDS == 0:
                _commit_encoding(marker, identity, progress, files)
        _commit_encoding(marker, identity, progress, files)


def _length_summary(histogram, rows):
    lengths = np.asarray(sorted(histogram), dtype=np.int64)
    cumulative = np.cumsum([histogram[int(length)] for length in lengths])
    ranks = (rows - 1) * np.asarray([0.5, 0.9, 0.95, 0.99, 1])
    lower = lengths[np.searchsorted(cumulative, np.floor(ranks), side="right")]
    upper = lengths[np.searchsorted(cumulative, np.ceil(ranks), side="right")]
    return dict(
        zip(("p50", "p90", "p95", "p99", "max"), lower + (upper - lower) * (ranks % 1))
    )


def _packed_summary(dataset, metadata, progress):
    cap = metadata["max_document_tokens"]
    rows, position = progress["documents"], progress["tokens"]
    splits, eligible_splits, presentations, length_counts = (
        Counter() for _ in range(4)
    )
    offsets = np.memmap(dataset / "offsets.i64", np.int64, mode="r")
    split = np.memmap(dataset / "split.u8", np.uint8, mode="r")
    presentation = np.memmap(dataset / "presentation.u8", np.uint8, mode="r")
    for start in range(0, rows, 1 << 17):
        stop = min(start + (1 << 17), rows)
        lengths = np.diff(offsets[start : stop + 1])
        split_codes = split[start:stop]
        presentation_codes = presentation[start:stop]
        unique, counts = np.unique(lengths, return_counts=True)
        length_counts.update(dict(zip(unique.tolist(), counts.tolist())))
        for name, code in SPLIT_CODES.items():
            matching = split_codes == code
            splits[name] += int(matching.sum())
            eligible_splits[name] += int((matching & (lengths <= cap)).sum())
        for name, code in PRESENTATION_CODES.items():
            presentations[name] += int((presentation_codes == code).sum())
    base_atoms, trace_tokens = progress["base_atoms"], progress["trace_tokens"]
    return {
        "source": metadata["source"],
        "documents": rows,
        "base_atoms": base_atoms,
        "trace_tokens": trace_tokens,
        "tokens": position,
        "ratio": trace_tokens / base_atoms if base_atoms else None,
        "entries": len(metadata["merge_entries"]),
        "max_document_tokens": cap,
        "ineligible_documents": rows - sum(eligible_splits.values()),
        "length": _length_summary(length_counts, rows),
        "splits": dict(splits),
        "eligible_splits": dict(eligible_splits),
        "presentations": dict(presentations),
        "packed_array_bytes": 2 * position + 8 * (rows + 1) + 2 * rows,
    }
