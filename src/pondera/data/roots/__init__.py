"""Prepare a combined root pool from PGN and ordered puzzle sources."""

from pathlib import Path

from pondera.data.roots.pool import index_pool, write_pool


def stage_sources(config, cache):
    """Provision the pinned sources without building the root pool."""
    from pondera.data.roots import pgn, puzzles

    cache = Path(cache)
    for source in config.sources:
        if source.kind == "pgn":
            pgn.ensure_archive(cache / source.name, source)
        else:
            puzzles.parquet_files(source, cache / source.name)


def prepare_pool(config, output, *, inputs=None, cache=None, offline=False):
    """Replay the configured sources, then split and order their unique positions."""
    from pondera.data.roots import pgn, puzzles

    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if cache is None:
        cache = output.parent / "source"
        if cache.resolve().is_relative_to(output.resolve()):
            cache = output.with_name(f".{output.name}-source")
    elif Path(cache).resolve().is_relative_to(output.resolve()):
        raise ValueError("Source cache must be outside the pool output")
    cache = Path(cache)
    inputs = inputs or {}
    unknown = set(inputs) - {source.name for source in config.sources}
    if unknown:
        raise ValueError(f"Unknown input sources: {sorted(unknown)}")
    reports = {}
    with index_pool(config.seed) as index:
        for source in sorted(config.sources, key=lambda source: source.kind != "pgn"):
            local = inputs.get(source.name)
            if source.kind == "pgn":
                archive = (
                    Path(local)
                    if local is not None
                    else pgn.ensure_archive(
                        cache / source.name, source, offline=offline
                    )
                )
                report = pgn.collect(
                    archive,
                    source,
                    config.roots.workers,
                    index,
                    local=local is not None,
                )
            else:
                files = puzzles.parquet_files(
                    source, cache / source.name, local=local, offline=offline
                )
                report = puzzles.collect(files, source, index, local=local is not None)
            reports[source.name] = report
        return write_pool(
            output,
            index,
            {
                "seed": config.seed,
                "validation_count": config.roots.validation_count,
                "source_order": list(reports),
                "sources": reports,
            },
        )
