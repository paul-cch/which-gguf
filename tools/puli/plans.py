"""Measure Puli memory with the same CPU backend as the Which GGUF? index."""

import argparse
import csv
import json
import subprocess
from collections import Counter
from pathlib import Path

from model import CREDIT, NAME, RELEASE, WORK, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--planner", type=Path, default=WORK.parent / "planner")
    args = parser.parse_args()
    print(CREDIT, flush=True)
    file = WORK / NAME
    report = json.loads((WORK / "verification.json").read_bytes())
    proof = json.loads((WORK / "cross-check.json").read_bytes())
    if (
        not proof["file_checked"]
        or file.stat().st_size != report["bytes"]
        or sha(file) != report["sha256"]
    ):
        raise ValueError(
            "Check the conversion and run verify.py on the finished file first."
        )
    tensors = report["tensors"]
    counts = Counter(t["type"] for t in tensors)
    if counts != {"Q4_K": 156, "Q8_0": 262, "F32": 313}:
        raise ValueError("Unexpected tensor type counts")
    loaded = sum(t["bytes"] for t in tensors)
    run = subprocess.run(
        [args.planner, file], check=True, text=True, stdout=subprocess.PIPE, timeout=300
    )
    header, *rows = run.stdout.splitlines()
    max_context = "1048576" if RELEASE == "1.5" else "131072"
    if header.split() != ["muse-glimmer", max_context, "27854794240", "52", "0"]:
        raise ValueError("Unexpected model metadata")
    seen = set()
    results = []
    for row in rows:
        kind, *numbers = row.split()
        ctx, weights, cache, compute, repack = map(int, numbers)
        if (
            weights != loaded
            or not all(n > 0 for n in (cache, compute))
            or not 0 <= repack <= weights
        ):
            raise ValueError("Unexpected buffer sizes")
        seen.add((kind, ctx))
        results.append(
            (kind, ctx, weights, cache, compute, repack, weights + cache + compute)
        )
    end = 19 if RELEASE == "1.5" else 18
    if len(results) != 3 * (end - 11) or seen != {
        (kind, 2**power) for kind in ("f16", "q8_0", "q4_0") for power in range(11, end)
    }:
        raise ValueError("Incomplete context or KV coverage")
    with (WORK / "memory.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            [
                "kv_type",
                "context_tokens",
                "model_bytes",
                "context_bytes",
                "compute_bytes",
                "repacked_subset_bytes",
                "total_bytes",
            ]
        )
        writer.writerows(results)
    (WORK / "gguf-SHA256SUMS").write_text(f"{report['sha256']}  {NAME}\n")
    print(report["sha256"], NAME)
    print(len(results), "plans,", counts)
    for k in ("Q4_K", "Q8_0"):
        sub = [t for t in tensors if t["type"] == k]
        relative = (
            sum(t["squared_error"] for t in sub) / sum(t["norm2"] for t in sub)
        ) ** 0.5
        print(k, "relative weight RMSE", f"{relative:.6%}")


if __name__ == "__main__":
    main()
