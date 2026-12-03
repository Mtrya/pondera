"""Export the shared eleven-column Hugging Face projection of a trace release."""

import argparse
import fcntl
import json
import shutil
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from pondera.data.dataset import (
    HF_COLUMNS,
    HF_SCHEMA,
    READABLE_DATA_FORMATS,
    TRACE_SCHEMA,
    parquet_sources,
    read_release,
)
from pondera.data.trace import READABLE_GRAMMAR_VERSIONS

SPLIT_NAMES = {"train": "train", "val": "validation"}
MAX_PART_BYTES = 256 * 1024**2
ROW_GROUP_ROWS = 1024


class _SplitParts:
    def __init__(self, directory, split, max_bytes):
        self.directory = directory
        self.split = split
        self.max_bytes = max_bytes
        self.files = []
        self.sink = self.writer = None
        self.rows = 0
        self.group = []
        self.group_rows = 0

    def add(self, batch):
        while batch.num_rows:
            take = min(ROW_GROUP_ROWS - self.group_rows, batch.num_rows)
            self.group.append(batch.slice(0, take))
            self.group_rows += take
            batch = batch.slice(take)
            if self.group_rows == ROW_GROUP_ROWS:
                self._write_group()

    def _write_group(self):
        group = pa.Table.from_batches(self.group, schema=HF_SCHEMA).combine_chunks()
        self.group = []
        self.group_rows = 0
        self._append(group)

    def _append(self, group, *, rollover=True):
        if self.writer is None:
            name = f"{self.split}-{len(self.files):08d}.parquet"
            self.path = self.directory / name
            self.sink = pa.OSFile(str(self.path), "wb")
            self.writer = pq.ParquetWriter(
                self.sink,
                HF_SCHEMA,
                compression="zstd",
                compression_level=3,
                use_dictionary=["turn", "final_move"],
            )
        self.writer.write_table(group, row_group_size=ROW_GROUP_ROWS)
        self.rows += group.num_rows
        # Leave room for the footer and most of the next compressed group.
        if rollover and self.sink.tell() >= self.max_bytes - self.max_bytes // 20:
            self._finish()

    def _close_writer(self):
        if self.writer is not None:
            self.writer.close()
            self.sink.close()
            self.writer = self.sink = None

    def _finish(self):
        self._close_writer()
        path, rows = self.path, self.rows
        self.rows = 0
        size = path.stat().st_size
        if size <= self.max_bytes or rows == 1:
            self.files.append(
                {"path": f"data/{path.name}", "rows": rows, "bytes": size}
            )
            return

        # A large group or footer can overshoot the estimate. Keep the prefix
        # together and move its last group into a new part. Only a single
        # oversized group needs to be split by rows.
        oversized = path.with_name(f".{path.name}.{uuid4().hex}")
        path.rename(oversized)
        try:
            with pq.ParquetFile(oversized) as source:
                groups = source.num_row_groups
                if groups == 1:
                    table = source.read_row_group(0)
                    middle = rows // 2
                    for half in (table.slice(0, middle), table.slice(middle)):
                        self._append(half, rollover=False)
                        self._finish()
                else:
                    for index in range(groups - 1):
                        self._append(source.read_row_group(index), rollover=False)
                    self._finish()
                    self._append(source.read_row_group(groups - 1), rollover=False)
                    self._finish()
        finally:
            oversized.unlink()

    def close(self):
        if self.group:
            self._write_group()
        if self.writer is not None:
            self._finish()


@contextmanager
def _export_stage(output):
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.with_name(f".{output.name}.export.lock")
    with lock.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if output.exists():
            raise FileExistsError(output)
        stage = output.with_name(f".{output.name}.exporting")
        if stage.exists():
            shutil.rmtree(stage)
        stage.mkdir()
        try:
            yield stage
        finally:
            if stage.exists():
                shutil.rmtree(stage)


def export_hf(release, output, batch_size=1024, *, max_part_bytes=MAX_PART_BYTES):
    """Write ordered split parts, bounded by bytes except for single rows."""
    if batch_size < 1 or max_part_bytes < 1:
        raise ValueError("Export batch size and part size must be positive")
    release, output = Path(release), Path(output)
    if output.exists():
        raise FileExistsError(output)
    manifest = read_release(release)
    if not manifest or not manifest.get("shards"):
        raise ValueError(f"Release has no completed shards: {release}")
    if manifest.get("format_version") not in READABLE_DATA_FORMATS:
        raise ValueError(
            f"Unsupported release format_version: {manifest.get('format_version')}"
        )
    if manifest.get("grammar_version") not in READABLE_GRAMMAR_VERSIONS:
        raise ValueError(
            f"Unsupported release grammar_version: {manifest.get('grammar_version')}"
        )
    counts = Counter()
    with _export_stage(output) as stage:
        directory = stage / "data"
        directory.mkdir(parents=True)
        splits = {
            label: _SplitParts(directory, name, max_part_bytes)
            for label, name in SPLIT_NAMES.items()
        }
        try:
            for path, expected, _ in parquet_sources(release, manifest):
                with pq.ParquetFile(path) as source:
                    schema = source.schema_arrow
                    legacy_presentation = (
                        schema.get_field_index("synthesis") < 0
                        and schema.get_field_index("presentation") >= 0
                    )
                    required = (
                        tuple(
                            "presentation" if name == "synthesis" else name
                            for name in HF_COLUMNS
                        )
                        if legacy_presentation
                        else HF_COLUMNS
                    )
                    if any(
                        schema.get_field_index(name) < 0
                        or schema.field(name).type
                        != (
                            pa.string()
                            if name == "presentation"
                            else TRACE_SCHEMA.field(name).type
                        )
                        for name in (*required, "split")
                    ):
                        raise ValueError(
                            f"Shard schema differs from the release contract: {path}"
                        )
                    if source.metadata.num_rows != expected:
                        raise ValueError(
                            f"Shard row count differs from its release: {path}"
                        )
                    for batch in source.iter_batches(
                        batch_size=batch_size,
                        columns=[*required, "split"],
                        use_threads=False,
                    ):
                        labels = batch["split"]
                        if legacy_presentation:
                            pres_values = batch["presentation"].to_pylist()
                            synthesis_array = pa.array(
                                [
                                    json.dumps({"presentation": value}, sort_keys=True)
                                    for value in pres_values
                                ],
                                type=pa.string(),
                            )
                            projected = pa.RecordBatch.from_arrays(
                                [
                                    synthesis_array
                                    if name == "synthesis"
                                    else batch[name]
                                    for name in HF_COLUMNS
                                ],
                                schema=HF_SCHEMA,
                            )
                        else:
                            projected = batch.select(HF_COLUMNS)
                        selected_rows = 0
                        for label, parts in splits.items():
                            selected = projected.filter(pc.equal(labels, label))
                            if selected.num_rows:
                                parts.add(selected)
                                counts[parts.split] += selected.num_rows
                                selected_rows += selected.num_rows
                        if selected_rows != batch.num_rows:
                            raise ValueError(f"Unknown release split in {path}")
            if not counts:
                raise ValueError("Release contains no rows")
            for parts in splits.values():
                parts.close()
        finally:
            for parts in splits.values():
                parts._close_writer()
        stage.rename(output)
    files = [file for parts in splits.values() for file in parts.files]
    return {"rows": dict(counts), "files": files, "columns": list(HF_COLUMNS)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--max-part-bytes", type=int, default=MAX_PART_BYTES)
    args = parser.parse_args()
    print(
        json.dumps(
            export_hf(
                args.release,
                args.output,
                args.batch_size,
                max_part_bytes=args.max_part_bytes,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
