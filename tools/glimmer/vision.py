"""Measure fixed, default and custom image-token budgets with the stock mtmd planner."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

from measure import WORK, check, collect

INPUTS = [
    ("int4", "meta-models", "INT4"),
    ("bf16", "unsloth", "BF16"),
    ("q4", "unsloth", "Q4_K_M"),
    ("q8", "ggml-org", "Q8_0"),
]
LOCAL = {
    "compact": "3c7f1ba483ff00dd1e30f9a06be0c2dee7fc42b605d87d66b109f7a17dcf410c",
    "wide": "00fc9bcaf0e3a2e00a403d38455ef19ede05306ec96eb211b7150d2b4ef8b13a",
}
CAPS = (128, 256, 512, 1024, 2048, 4096)


def measure_file(name, path):
    for limit in (0, *CAPS):
        cmd = [
            "prlimit",
            "--as=8589934592",
            "--cpu=60",
            "--core=0",
            "--",
            WORK.parent / "vision/plan",
            path,
            str(limit),
        ]
        p = subprocess.run(cmd, check=True, capture_output=True, timeout=100, text=True)
        header, *types = p.stdout.splitlines()
        cap, noncausal, audio_in, audio_out, weights, total, tensors = map(
            int, header.split()
        )
        check(
            (noncausal, audio_in, audio_out, tensors) == (0, 0, 0, 810),
            "unexpected encoder",
        )
        check((limit or 1024) == cap and total > weights > 0, "image cap or buffers")
        check(weights == sum(int(t.split()[1]) for t in types), "weight mismatch")
        yield {
            "variant": name,
            "limit": limit,
            "image_tokens": cap,
            "file_bytes": path.stat().st_size,
            "weights": weights,
            "scratch": total - weights,
            "total": total,
        }


def pinned():
    inventory = json.loads((collect.ROOT / "docs/vision.json").read_text())
    for name, owner, quant in INPUTS:
        (model,) = (
            rec
            for rec in inventory["files"]
            if rec["repo"] == f"{owner}/Muse-Glimmer-1.5-30B-GGUF"
            and rec["path"] == f"mmproj-Muse-Glimmer-1.5-30B-{quant}.gguf"
        )
        yield name, model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in LOCAL:
        parser.add_argument(
            "--" + name, type=Path, default=WORK / f"glimmer-{name}.gguf"
        )
    parser.add_argument("--output", type=Path, default=WORK / "vision.csv")
    args = parser.parse_args()
    rows = []
    for name, model in pinned():
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            path = collect.prepare(model, {"files": [model]}, Path(tmp))
            rows.extend(measure_file(name, path))
    for name, signature in LOCAL.items():
        path = getattr(args, name)
        with path.open("rb") as stream:
            check(hashlib.file_digest(stream, "sha256").hexdigest() == signature, name)
        rows.extend(measure_file(name, path))
    with args.output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("Verified", len(rows), "projector plans.")


if __name__ == "__main__":
    main()
