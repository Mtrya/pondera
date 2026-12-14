"""Constructed edge-case records derived from the real trace fixtures."""

import json
import re
from pathlib import Path


def trace_config_text(
    width=1, depth=4, joint=None, presentations=None, timeout=None, *, release_workers=1
):
    text = Path("configs/data.toml").read_text(encoding="utf-8")
    if joint is None:
        joint = [{"width": width, "depth": depth, "probability": 1.0}]
    entries = [
        "{ "
        + ", ".join(f"{key} = {json.dumps(value)}" for key, value in entry.items())
        + " }"
        for entry in joint
    ]
    search = (
        f"[search]\nhash_mb = 256\ntimeout_seconds = {3600 if timeout is None else timeout}\njoint = ["
        + ", ".join(entries)
        + "]\n\n"
    )
    text = re.sub(r"(?ms)^\[search\]\n.*?(?=^\[)", lambda _: search, text)
    release = f"[release]\nshard_size = 1024\nworkers = {release_workers}\nstart_shard = 0\n\n"
    text = re.sub(r"(?ms)^\[release\]\n.*?(?=^\[)", lambda _: release, text)
    if presentations is not None:
        table = (
            "{ "
            + ", ".join(f"{key} = {value}" for key, value in presentations.items())
            + " }"
        )
        text = re.sub(
            r"^presentations =.*$",
            lambda _: f"presentations = {table}",
            text,
            flags=re.MULTILINE,
        )
    return text


def engine_order_sidecar_lines(lines):
    """Rank c5f2 above f6e4 with a lower raw score and a lower value bin."""
    events = [json.loads(line) for line in lines]
    for event in events:
        if event.get("round") != 1:
            continue
        if event["type"] == "round_end":
            f6e4, c5f2, c6d4 = event["rank"]
            f6e4["wdl"] = [0, 100, 900]
            event["rank"] = [c5f2, f6e4, c6d4]
        elif event.get("attempt") == 1 and event.get("bound") == "exact":
            if event["type"] == "attempt":
                event["wdl"] = [0, 100, 900]
            elif event.get("path") == ["f6e4"]:
                event["wdl"] = [900, 100, 0]
    return [json.dumps(item, separators=(",", ":")) for item in events]


def read_release_rows(directory):
    from pondera.data.dataset import row_presentation
    from pondera.data.pipeline import load_manifest, verify_shard_files
    from pondera.data.trace import derive_trace_roles

    directory = Path(directory)
    release = load_manifest(directory / "release.json")
    output = {}
    for shard in release["shards"]:
        _, rows, arrays = verify_shard_files(directory, shard)
        for index, row in enumerate(rows):
            length = int(arrays["trace_atom_count"][index])
            tokens = arrays["trace_atom_ids"][index][:length]
            output[(row["root_id"], row_presentation(row))] = {
                "row": row,
                "trace_tokens": tuple(int(value) for value in tokens),
                "trace_roles": tuple(
                    int(value) for value in derive_trace_roles(tokens)
                ),
            }
    return output
