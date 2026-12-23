"""Replay six CPU image budgets for each of the three Nano projectors."""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

from vision import LIMITS, plan

FILES = {
    "bf16": (
        "BF16.gguf",
        "6bbdcc3e5c69bc909d19fbd9f7eaaf35096018354398ec723198d932b0b1087b",
    ),
    "q8": (
        "Q8.gguf",
        "8684b6ce25ab0206fb4fdcf61d491ad9ae9d685c5f0282b580aee67778061345",
    ),
    "fit": (
        "fit.gguf",
        "f9ff649cd96227bc4f9c000c933ff5426a5d0b0e042da245b841bb988eeaa85a",
    ),
}


def measure(folder):
    with (
        Path(__file__).resolve().parents[2] / "data/nemo-vision.csv"
    ).open() as stream:
        known = {(r["sha256"], int(r["limit"])): r for r in csv.DictReader(stream)}
    for label, (name, expected) in FILES.items():
        path = folder / name
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != expected and label != "fit":
            raise ValueError(f"Different input {name}")
        if digest != expected:
            print("Local conversion differs from the publication. SHA-256", digest)
        if label == "fit" and path.stat().st_size > 2**30:
            raise ValueError("Exceeded 1 GiB")
        for cap in LIMITS:
            result = plan(path, cap)
            if result is None:
                raise ValueError(f"Unsupported image plan for {name} at {cap}")
            if label != "fit":
                ref = known[digest, cap]
                if any(int(ref[k]) != val for k, val in result.items()):
                    raise ValueError(f"Different CPU allocation for {name} at {cap}")
            yield {
                "variant": label,
                "sha256": digest,
                "file_bytes": path.stat().st_size,
                "limit": cap,
                **result,
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = list(measure(args.folder))
    with args.output.open("x", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    print("Saved", len(rows), "CPU plans")


if __name__ == "__main__":
    main()
