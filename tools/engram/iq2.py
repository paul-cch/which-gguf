"""Measure UD-IQ2_XXS with the original and the fitted ternary second shard."""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
from pathlib import Path

import quality

BASE_SHA = "a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b"
SMALL_SHA = "fc257e067629de876bbaa2c16ffc64de77b9eb09be0f6f7409970218ddbd46d8"
BASE = "Qwen4-35B-A3B-UD-IQ2_XXS"
SMALL = "Qwen4-35B-A3B-Engram-UD-IQ2_XXS"


def paths(folder, stem):
    return [folder / f"{stem}-{i:05d}-of-00002.gguf" for i in (1, 2)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--files", type=Path, required=True, help="Original pair and wiki.test.raw"
    )
    parser.add_argument(
        "--compact",
        type=Path,
        required=True,
        help="Engram pair with matching numbered files",
    )
    parser.add_argument(
        "--private", type=Path, required=True, help="Private working directory"
    )
    parser.add_argument(
        "--predict", type=Path, required=True, help="Same b13638 predictor as for Q3"
    )
    args = parser.parse_args()
    os.umask(0o077)
    args.private.mkdir(parents=True, exist_ok=True)
    output = args.private / "predictions.csv"
    if output.exists():
        raise FileExistsError("Use a fresh private directory")
    first, second = paths(args.files, BASE)
    same, small = paths(args.compact, SMALL)
    checks = {
        first: BASE_SHA,
        second: quality.INPUTS[quality.SECOND],
        same: BASE_SHA,
        small: SMALL_SHA,
        args.files / quality.CORPUS: quality.INPUTS[quality.CORPUS],
    }
    for path, digest in checks.items():
        if path == same and first.samefile(same):
            continue
        if quality.digest(path) != digest:
            raise ValueError(f"Unexpected digest for {path.name}")
    signature = [
        *checks.values(),
        quality.digest(args.predict),
        quality.digest(Path(quality.__file__)),
        quality.digest(Path(__file__)),
    ]
    rows = []
    baseline = quality.capture(args, "IQ4_NL", second, signature, pair=first)
    trial = quality.capture(args, "PTQ1_0", small, signature, pair=same)
    for name, run, sha in (
        ("IQ4_NL", baseline, quality.INPUTS[quality.SECOND]),
        ("PTQ1_0", trial, SMALL_SHA),
    ):
        rows.extend(
            quality.compare(
                baseline, run, name, sha, quant="UD-IQ2_XXS", backbone_sha=BASE_SHA
            )
        )
    if len(rows) != quality.WINDOWS * 2:
        raise ValueError("Incomplete paired evaluation")
    for path, record in (baseline, trial):
        if (
            path.is_symlink()
            or path.stat().st_nlink != 1
            or quality.digest(path) != record["sha256"]
        ):
            raise ValueError("Private capture changed")
    tmp = output.with_suffix(".partial")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(output)
    print(
        "Predictions",
        sum(r["predictions"] for r in rows),
        "SHA-256",
        hashlib.sha256(output.read_bytes()).hexdigest(),
    )
    baseline[0].unlink()
    trial[0].unlink()


if __name__ == "__main__":
    main()
