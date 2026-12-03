"""Ragged Parquet trace storage shared by HF and local dataset pipelines."""

import json
import os
from pathlib import Path
from uuid import uuid4

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from pondera.chess.vocabulary import CHESS_VOCAB_SIZE

DATA_FORMAT_VERSION = 14
READABLE_DATA_FORMATS = (12, 13, DATA_FORMAT_VERSION)
TRACE_ARRAYS = ("trace_atom_ids", "trace_atom_count")
HF_SCHEMA = pa.schema(
    [
        ("fen", pa.string()),
        ("repetition", pa.int16()),
        ("turn", pa.string()),
        ("teacher_depth", pa.int16()),
        ("teacher_width", pa.int16()),
        ("trace_text", pa.string()),
        ("final_move", pa.string()),
        ("final_value", pa.float32()),
        ("mate_distance", pa.int16()),
        ("synthesis", pa.string()),
        ("source", pa.string()),
    ]
)
LOCAL_ONLY_SCHEMA = pa.schema(
    [
        ("root_id", pa.string()),
        ("split", pa.string()),
        ("trace_atom_ids", pa.list_(pa.int32())),
        ("trace_atom_count", pa.int32()),
    ]
)
TRACE_SCHEMA = pa.schema([*HF_SCHEMA, *LOCAL_ONLY_SCHEMA])
HF_COLUMNS = tuple(field.name for field in HF_SCHEMA)
LOCAL_ONLY_COLUMNS = tuple(field.name for field in LOCAL_ONLY_SCHEMA)
ROOT_COLUMNS = [
    field.name
    for field in TRACE_SCHEMA
    if not pa.types.is_list(field.type) and field.name != "trace_text"
]


def write_manifest(path, payload, *, durable=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            if durable:
                handle.flush()
                os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_manifest(path):
    path = Path(path)
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def read_release(directory):
    """Read the ordered completed snapshot, or return empty for standalone Parquet."""
    from pondera.data.progress import PROGRESS_FILE

    directory = Path(directory)
    manifest = load_manifest(directory / "release.json")
    if not manifest and (directory / PROGRESS_FILE).is_file():
        raise ValueError(f"Curation is incomplete: {directory}")
    return manifest


def parquet_sources(directory, manifest=None):
    """Yield (path, expected rows or None, split) in release or split-file order."""
    directory = Path(directory)
    manifest = read_release(directory) if manifest is None else manifest
    if manifest:
        for shard in manifest["shards"]:
            path = directory / shard["path"]
            if path.suffix != ".parquet":
                path /= "data.parquet"
            rows = shard["rows"]
            if type(rows) is not int or rows < 0:
                raise ValueError(f"Invalid shard row count in the release: {path}")
            yield path, rows, shard.get("split")
        return
    root = directory / "data" if (directory / "data").is_dir() else directory
    paths = [root] if root.is_file() else sorted(root.glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No Parquet data in {directory}")
    splits = {"train": "train", "validation": "val", "val": "val"}
    for path in paths:
        yield (
            path,
            None,
            splits.get(path.stem.split("-")[0]),
        )


def row_presentation(row):
    """Return a row's presentation from either synthesis JSON or legacy column."""
    if "presentation" in row and row["presentation"] is not None:
        return row["presentation"]
    synthesis = row.get("synthesis")
    if isinstance(synthesis, str):
        synthesis = json.loads(synthesis)
    if isinstance(synthesis, dict):
        return synthesis.get("presentation")
    return None


def write_trace_rows(directory, rows):
    """Store unpadded rows with shared fields and local machine arrays."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    records = [
        {
            **row,
            "synthesis": json.dumps(row["synthesis"], sort_keys=True)
            if isinstance(row.get("synthesis"), dict)
            else row.get("synthesis"),
            "source": json.dumps(row["source"], sort_keys=True)
            if row.get("source") is not None
            else None,
        }
        for row in rows
    ]
    table = pa.Table.from_pylist(records, schema=TRACE_SCHEMA)
    pq.write_table(
        table,
        directory / "data.parquet",
        compression="zstd",
        compression_level=3,
        row_group_size=1024,
        use_dictionary=["turn", "split", "final_move"],
    )


def read_root_rows(directory):
    path = Path(directory) / "data.parquet"
    schema = pq.read_schema(path)
    columns = [name for name in ROOT_COLUMNS if schema.get_field_index(name) >= 0]
    if (
        schema.get_field_index("synthesis") < 0
        and schema.get_field_index("presentation") >= 0
    ):
        columns.append("presentation")
    rows = pq.read_table(path, columns=columns, use_threads=False).to_pylist()
    for row in rows:
        if row.get("source") is not None:
            row["source"] = json.loads(row["source"])
        if isinstance(row.get("synthesis"), str):
            row["synthesis"] = json.loads(row["synthesis"])
    return rows


class RaggedArray:
    """Numpy views of an Arrow list column, addressed one row at a time."""

    def __init__(self, column):
        if isinstance(column, pa.ChunkedArray):
            column = column.combine_chunks()
        self.values = column.values.to_numpy(zero_copy_only=False)
        self.offsets = column.offsets.to_numpy(zero_copy_only=False)
        self.dtype = self.values.dtype

    def __len__(self):
        return len(self.offsets) - 1

    def __getitem__(self, index):
        return self.values[self.offsets[index] : self.offsets[index + 1]]

    @property
    def lengths(self):
        return np.diff(self.offsets)


def _arrays_from_table(table):
    return {
        "trace_atom_ids": RaggedArray(table["trace_atom_ids"]),
        "trace_atom_count": table["trace_atom_count"].to_numpy(),
    }


def load_trace_arrays(directory):
    table = pq.read_table(
        Path(directory) / "data.parquet", columns=list(TRACE_ARRAYS), use_threads=False
    )
    return _arrays_from_table(table)


def presentation_column(schema):
    """Return the column carrying presentation info in v14 or legacy shards."""
    if schema.get_field_index("synthesis") >= 0:
        return "synthesis"
    if schema.get_field_index("presentation") >= 0:
        return "presentation"
    raise ValueError("Curated shard lacks both synthesis and presentation columns")


def open_trace_shard(path, expected_rows, columns):
    file = pq.ParquetFile(path)
    if expected_rows is not None and file.metadata.num_rows != expected_rows:
        raise ValueError(f"Shard row count differs from its release: {path}")
    schema = file.schema_arrow
    for name in (*TRACE_ARRAYS, *columns):
        index = schema.get_field_index(name)
        expected_type = (
            pa.string() if name == "presentation" else TRACE_SCHEMA.field(name).type
        )
        if index < 0 or schema.field(index).type != expected_type:
            raise ValueError(f"Curated shard needs a valid {name} column: {path}")
    return file


def iter_atom_batches(file, columns, batch_size):
    """Project document metadata and NumPy views of the stored base atoms."""
    for batch in file.iter_batches(
        columns=[*columns, *TRACE_ARRAYS], batch_size=batch_size, use_threads=False
    ):
        arrays = _arrays_from_table(batch)
        validate_trace_arrays(arrays, batch.num_rows)
        yield batch.select(columns).to_pylist(), arrays["trace_atom_ids"]


def validate_trace_arrays(arrays, rows=None):
    """Check ragged array types, lengths, and trace atom IDs."""
    if not arrays:
        raise ValueError("A Trace dataset needs token arrays")
    row_count = len(next(iter(arrays.values())))
    if rows is not None and row_count != rows:
        raise ValueError("Trace arrays do not match the declared row count")
    for name, array in arrays.items():
        if len(array) != row_count:
            raise ValueError(f"Trace array {name} has a different row count")
        if array.dtype != np.int32:
            raise ValueError(f"Trace array {name} has an unexpected dtype")
    trace = arrays.get("trace_atom_ids")
    if trace is not None and np.any(trace.lengths < 1):
        raise ValueError("Trace rows cannot be empty")
    if (
        trace is not None
        and trace.values.size
        and (trace.values.min() < 0 or trace.values.max() >= CHESS_VOCAB_SIZE)
    ):
        raise ValueError("Local trace arrays must contain base atom IDs")
    lengths = arrays.get("trace_atom_count")
    if (
        lengths is not None
        and trace is not None
        and not np.array_equal(lengths, trace.lengths)
    ):
        raise ValueError("Trace lengths do not match their examples")
