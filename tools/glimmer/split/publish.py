"""Rebuild the Glimmer comparison from the CSV or 12 glimmer-fit reports."""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import fit

CSV = ROOT / "data/glimmer-8gb/plans.csv"
JS = ROOT / "docs/glimmer-8gb/plans.js"
BUILD = "b13710-5090ef288"
HEADER = [
    "context",
    "cache",
    "placement",
    *(f"{side}_{field}_mib" for side in ("gpu", "host") for field in fit.FIELDS),
]


def validate(data):
    expected = [(c, k, p) for c in fit.CONTEXTS for k in fit.CACHES for p in fit.PLACES]
    if set(data) != set(expected):
        raise ValueError("Check all 1,320 placements.")
    for key in expected:
        values = data[key]
        if len(values) != 8 or not all(
            type(v) is int and 0 <= v <= 16384 for v in values
        ):
            raise ValueError(f"Unexpected MiB values at {key}")
        for i in [0, 4]:
            if not 0 <= values[i + 3] - sum(values[i : i + 3]) <= 2:
                raise ValueError(f"Inconsistent total at {key}")
        if not (
            7661 <= values[0] + values[4] <= 7664
            and values[1] + values[5] > 0
            and values[2] * values[6]
        ):
            raise ValueError(f"Missing memory at {key}")
    return expected


def from_reports(paths):
    data = {}
    for path in paths:
        obj = json.loads(path.read_bytes())
        if (obj["schema"], obj["sha256"], obj["build"], obj["device"]) != (
            fit.VERSION,
            fit.SHA,
            BUILD,
            "Vulkan0",
        ):
            raise ValueError("Use the pinned GGUF and Vulkan0 on llama.cpp b13710.")
        for p, *values in obj["rows"]:
            key = obj["context"], obj["cache"], p
            if key in data:
                raise ValueError(f"Duplicate measurement at {key}")
            data[key] = values
    return data


def from_csv():
    with CSV.open(encoding="utf-8", newline="") as f:
        rows = csv.reader(f)
        if next(rows) != HEADER:
            raise ValueError("Check CSV columns.")
        data = {}
        for ctx, k, p, *values in rows:
            key = int(ctx), k, p
            if key in data:
                raise ValueError(f"Duplicate measurement at {key}")
            data[key] = list(map(int, values))
    return data


def encode(data):
    keys = validate(data)
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(HEADER)
    for key in keys:
        writer.writerow([*key, *data[key]])
    plans = {
        "schema": fit.VERSION,
        "sha256": fit.SHA,
        "build": BUILD,
        "device": "Vulkan0",
        "repo": fit.REPO,
        "revision": fit.REV,
        "name": fit.NAME,
        "rules": fit.RULES,
        "sets": [
            {
                "context": c,
                "cache": k,
                "rows": [[p, *data[c, k, p]] for p in fit.PLACES],
            }
            for c in fit.CONTEXTS
            for k in fit.CACHES
        ],
    }
    script = (
        "globalThis.GlimmerPlans = " + json.dumps(plans, separators=(",", ":")) + ";\n"
    )
    return {CSV: stream.getvalue().encode(), JS: script.encode()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reports", type=Path, nargs="*")
    cli.add_argument(
        "--write", action="store_true", help="Replace plans.csv and plans.js"
    )
    args = cli.parse_args()
    outputs = encode(from_reports(args.reports) if args.reports else from_csv())
    for name, payload in outputs.items():
        if args.write:
            name.write_bytes(payload)
        if name.read_bytes() != payload:
            raise SystemExit(f"{name.name} differs")
        print(name.name, len(payload), "bytes")
