"""Measure single-slot Pack of Pups server plans and validate each K/V combination."""

from __future__ import annotations

import argparse
import csv
import io
import itertools
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from collect import prepare
from paired_scores import require

FORMATS = ("f16", "q8_0", "q4_0")
CONTEXTS = tuple(2**p for p in range(11, 19))
MODELS = ("iq2_mix", "q2_k")


def typed(record):
    keys = ("variant", "key_type", "value_type", "cache")
    return {k: v if k in keys else int(v) for k, v in record.items()}


def load(path):
    with path.open() as f:
        return [typed(r) for r in csv.DictReader(f)]


def measure(binary, source, tag):
    p = subprocess.run(
        ["prlimit", "--as=4294967296", "--cpu=300", "--core=0", "--", binary, source],
        stdout=subprocess.PIPE,
        check=True,
        text=True,
        timeout=1200,
    )
    return [{"variant": tag, **typed(r)} for r in csv.DictReader(io.StringIO(p.stdout))]


def validate(plans, control):
    ordered = list(itertools.product(MODELS, CONTEXTS, FORMATS, FORMATS))
    reference = {(p["variant"], p["context_tokens"], p["cache"]): p for p in control}
    require(len(reference) == len(control) == 48, "Incomplete fit reference")
    grid = {
        (r["variant"], r["context_tokens"], r["key_type"], r["value_type"]): r
        for r in plans
    }
    require(
        list(grid) == ordered and len(plans) == len(grid), "Unexpected server plans"
    )
    for (variant, n, k, v), p in grid.items():
        ref = reference[variant, n, k]
        require(
            p["lazy_bytes"] == ref["lazy_bytes"] == 4_480_100_352
            and p["model_bytes"] == ref["model_bytes"]
            and p["total_bytes"]
            == p["model_bytes"] + p["context_bytes"] + p["compute_bytes"]
            and p["compute_bytes"] > 0,
            "Unexpected CPU buffers",
        )
        if k == v:
            require(
                p["context_bytes"] == ref["context_bytes"], "Different baseline state"
            )
        # A mixed pair should change only the two independent cache terms.
        expected = (
            grid[variant, n, k, "f16"]["context_bytes"]
            + grid[variant, n, "f16", v]["context_bytes"]
            - grid[variant, n, "f16", "f16"]["context_bytes"]
        )
        require(p["context_bytes"] == expected, "Non-additive cache")
        a, b = grid[MODELS[0], n, k, v], grid[MODELS[1], n, k, v]
        require(
            a["context_bytes"] == b["context_bytes"]
            and a["compute_bytes"] == b["compute_bytes"],
            "Different context or compute buffers between models",
        )
    for variant, n, fixed in itertools.product(MODELS, CONTEXTS, FORMATS):
        for pairs in ([(fixed, t) for t in FORMATS], [(t, fixed) for t in FORMATS]):
            sizes = [grid[variant, n, k, v]["context_bytes"] for k, v in pairs]
            require(sizes[0] > sizes[1] > sizes[2], "Cache format not applied")
    return plans


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--planner", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require(not args.out.exists(), "Use a fresh destination")
    manifest = json.loads((args.report / "pack-of-pups.json").read_bytes())
    ref = load(args.report / "pack-of-pups-memory.csv")
    plans = []
    with tempfile.TemporaryDirectory(dir=args.build) as tmp:
        for tag in MODELS:
            source = manifest["models"][tag]
            files = source["files"]
            if tag == "iq2_mix":
                require(
                    all(
                        (args.build / f["path"]).stat().st_size == f["bytes"]
                        for f in files
                    ),
                    "Missing mixed weights",
                )
                first = args.build / files[0]["path"]
            else:
                first = prepare(source, source, Path(tmp))
            plans.extend(measure(args.planner, first, tag))
    validate(plans, ref)
    with args.out.open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=plans[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(plans)
    print("Validated", len(plans), "server plans against", len(ref), "fit plans")


if __name__ == "__main__":
    main()
