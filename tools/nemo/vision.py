"""Plan the vision files in the Nano sample with llama.cpp's mtmd library."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from collect import WORK, prepare

LIMITS = (0, 128, 256, 512, 1024, 2048)


def plan(file, limit):
    cmd = [
        "prlimit",
        "--as=5368709120",
        "--cpu=60",
        "--core=0",
        "--",
        WORK / "vision/plan",
        file,
        str(limit),
    ]
    process = subprocess.run(
        cmd, check=False, capture_output=True, timeout=180, text=True
    )
    if process.returncode:
        if process.returncode == -6 and "a->type == b->type" in process.stderr:
            return None
        raise RuntimeError(f"Unexpected planner error {process.returncode}")
    first, *types = process.stdout.splitlines()
    cap, noncausal, audio, generation, weights, total, tensors = map(int, first.split())
    if (cap, noncausal, audio, generation, tensors) != (limit or 2116, 0, 0, 0, 277):
        raise ValueError(f"Unexpected image setting ({first})")
    if not (total > weights > 0 and weights == sum(int(t.split()[1]) for t in types)):
        raise ValueError("Unexpected tensor sizes")
    return {
        "image_tokens": cap,
        "model_bytes": weights,
        "compute_bytes": total - weights,
        "total_bytes": total,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=WORK / "nemo/vision.csv")
    args = cli.parse_args()
    rows = []
    for src in json.loads((HERE / "sources.json").read_bytes()):
        for part in src["vision"]:
            key = {
                "repo_id": src["repo"],
                "revision": src["revision"],
                "path": part["path"],
                "sha256": part["sha256"],
                "file_bytes": part["bytes"],
            }
            with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
                file = prepare(src, {"files": [part]}, Path(tmp))
                default = plan(file, 0)
                if not default:
                    if not src["repo"].startswith("magnitudedev/"):
                        raise ValueError("New mtmd failure")
                    print(
                        "Not planned",
                        key["path"],
                        key["sha256"],
                        "ggml tensor type assertion",
                    )
                    continue
                for k in LIMITS:
                    result = plan(file, k) if k else default
                    if not result:
                        raise ValueError("Image cap failed")
                    rows.append({**key, "limit": k, **result})
    if len(rows) != len(LIMITS) * 7:
        raise ValueError("Unexpected vision coverage")
    with args.out.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "Nano projector plans")


if __name__ == "__main__":
    main()
