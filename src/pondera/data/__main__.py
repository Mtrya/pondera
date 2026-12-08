"""Prepare roots, curate traces, or fit a vocabulary and encode a dataset."""

import argparse
import json
import signal
from pathlib import Path

from pondera.data.config import DEFAULT_CONFIG_PATH, load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Provision sources and prepare roots")
    prepare.add_argument(
        "--input",
        action="append",
        default=[],
        metavar="SOURCE=PATH",
        help="Use a local input for a configured source",
    )
    prepare.add_argument("--cache", type=Path)
    prepare.add_argument("--output", type=Path)
    modes = prepare.add_mutually_exclusive_group()
    modes.add_argument(
        "--stage-only", action="store_true", help="Cache the pinned sources and stop"
    )
    modes.add_argument(
        "--offline", action="store_true", help="Use the staged pinned source cache"
    )
    curate = commands.add_parser("curate", help="Produce traces from a prepared pool")
    curate.add_argument("--input", required=True, type=Path)
    curate.add_argument("--engine", default="stockfish")
    encode = commands.add_parser(
        "encode", help="Fit a merge vocabulary and encode traces"
    )
    encode.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Curated release with stored trace atoms",
    )
    encode.add_argument(
        "--dictionary",
        type=Path,
        help="Reuse a fitted dictionary JSON (fit checkpoint or saved copy) "
        "instead of fitting a new vocabulary",
    )
    probe = commands.add_parser(
        "probe-puzzles",
        help="Export a stratified probe JSONL from the held-out puzzle tail",
    )
    probe.add_argument(
        "--input", type=Path, help="Local puzzle Parquet file or directory"
    )
    probe.add_argument("--cache", type=Path)
    probe.add_argument("--offline", action="store_true")
    probe.add_argument(
        "--exclude-pool",
        type=Path,
        help="Prepared root pool directory or Parquet/JSONL whose positions are excluded",
    )
    probe.add_argument("--count", type=int, default=1024)
    probe.add_argument("--seed", type=int)
    for command in (prepare, curate, encode, probe):
        command.add_argument("--config", default=DEFAULT_CONFIG_PATH, type=Path)
        if command is not prepare:
            command.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.command == "prepare":
        from pondera.data.roots import prepare_pool, stage_sources
        from pondera.data.roots.pool import POOL_FILE

        if args.stage_only:
            if args.cache is None or args.input or args.output is not None:
                parser.error(
                    "--stage-only requires --cache and takes no --input or --output"
                )
            stage_sources(config, args.cache)
            print(json.dumps({"source_cache": str(args.cache)}, indent=2))
            return
        if args.output is None:
            parser.error("prepare requires --output")
        inputs = {}
        for value in args.input:
            name, separator, path = value.partition("=")
            if not separator or not name or not path or name in inputs:
                parser.error("--input requires distinct SOURCE=PATH values")
            inputs[name] = Path(path)
        manifest = prepare_pool(
            config, args.output, inputs=inputs, cache=args.cache, offline=args.offline
        )
        result = {
            "root_pool": str(args.output / POOL_FILE),
            "roots": sum(manifest["counts"].values()),
            "pool_id": manifest["pool_id"],
        }
    elif args.command == "curate":
        from pondera.data.pipeline import run_pipeline

        previous_handler = signal.signal(signal.SIGTERM, signal.default_int_handler)
        try:
            result = run_pipeline(config, args.input, args.output, engine=args.engine)
        finally:
            signal.signal(signal.SIGTERM, previous_handler)
    elif args.command == "encode":
        from pondera.data.tokenize import load_dictionary, merge_and_encode

        result = merge_and_encode(
            args.input,
            args.output,
            config.merge,
            max_document_tokens=config.max_document_tokens,
            dictionary=None
            if args.dictionary is None
            else load_dictionary(args.dictionary),
        )
    else:
        from pondera.data.roots.puzzles import export_probe_puzzles, parquet_files

        puzzle_sources = [
            source for source in config.sources if source.kind == "lichess_puzzles"
        ]
        if len(puzzle_sources) != 1:
            parser.error("probe-puzzles requires exactly one lichess_puzzles source")
        source = puzzle_sources[0]
        if args.input is None and args.cache is None:
            parser.error("probe-puzzles requires --input or --cache")
        files = parquet_files(
            source,
            None if args.cache is None else args.cache / source.name,
            local=args.input,
            offline=args.offline,
        )
        result = export_probe_puzzles(
            files,
            source,
            args.output,
            count=args.count,
            seed=config.seed if args.seed is None else args.seed,
            exclude_pool=args.exclude_pool,
            local=args.input is not None,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
