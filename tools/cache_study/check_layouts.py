"""Verify the paired full and compact context buffers against two llama.cpp TSVs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
LAYOUTS = HERE / "data/matched-layouts.json"


def expected(record):
    lookups = {}
    for kind, field in (("0", "compact_context_bytes"), ("1", "context_bytes")):
        for n, formats in record[field].items():
            for pair, value in formats.items():
                k, _, v = pair.partition(":")
                lookups[n, kind, k, v or k] = value
    if len(lookups) != 36:
        raise ValueError("Expected 36 sizes for each model")
    return lookups


def check(model, file, record):
    lookup = expected(record)
    seen = set()
    with file.open("r", encoding="ascii", newline="") as src:
        reader = csv.reader(src, delimiter="\t")
        columns = [
            "context_tokens",
            "swa_full",
            "key_type",
            "value_type",
            "context_bytes",
        ]
        if next(reader, None) != columns:
            raise ValueError(f"{model} has the wrong header")
        for n, policy, k, v, size in reader:
            key = n, policy, k, v
            if key in seen or int(size) != lookup.get(key):
                raise ValueError(f"{model} {key} has a duplicate or unexpected size")
            seen.add(key)
    if seen != set(lookup):
        raise ValueError(f"{model} is missing one or more layouts")
    return len(seen)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--qwen4", type=Path, required=True, help="Qwen4 TSV from matched-plans"
    )
    cli.add_argument(
        "--glimmer", type=Path, required=True, help="Glimmer TSV from matched-plans"
    )
    args = cli.parse_args()
    models = json.loads(LAYOUTS.read_bytes())["models"]
    for name in ("glimmer", "qwen4"):
        count = check(name, getattr(args, name), models[name])
        print(name, count, "context allocations agree")
