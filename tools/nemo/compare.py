"""Compare Nano image features on the same 28 inputs, excluding row separators."""

import argparse
import csv
import hashlib
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from glimmer.compare import LABELS, compare

WIDTH = 3072
VARIANTS = ("q8", "fit")


def samples(folder, archive):
    """Cross-check the source file, image label, dimensions and RGB digest."""
    info = {}
    raw = (archive.parent / "images.txt").read_text().splitlines()
    if len(raw) != 12:
        raise ValueError("Expected 8 calibration and 4 evaluation images")
    for index, label in enumerate(LABELS, 8):
        name, original, w, h, digest = raw[index].split()
        if (name, original) != (f"test-{index:02}.rgb", label):
            raise ValueError("Unexpected evaluation image")
        info[name] = (archive, "scikit-image", label, w, h, digest)

    charts = (folder / "charts.txt").read_text().splitlines()
    with (HERE.parents[1] / "data/qwen4-chartqa.csv").open() as f:
        source = [r for r in csv.DictReader(f) if r["variant"] == "bf16"]
    if len(charts) != 24 or len(source) != 100:
        raise ValueError("Unexpected chart count")
    for i, line in enumerate(charts, 1):
        name, row, w, h, png, digest = line.split()
        ref = source[i - 1]
        if (name, row, png) != (f"chart-{i:02}.rgb", ref["row"], ref["image_sha256"]):
            raise ValueError("Expected the first 12 charts in each ChartQA group")
        info[name] = (folder / "charts", "ChartQA", row, w, h, digest)

    result = {}
    for name, (directory, group, label, w, h, digest) in info.items():
        data = (directory / name).read_bytes()
        if (
            struct.unpack("<II", data[:8]) != (int(w), int(h))
            or len(data) != 8 + int(w) * int(h) * 3
            or hashlib.sha256(data).hexdigest() != digest
        ):
            raise ValueError(f"{name} failed RGB validation")
        result[name] = {"group": group, "image": label, "rgb_sha256": digest}
    if len({s["rgb_sha256"] for s in result.values()}) != 28:
        raise ValueError("Expected 28 distinct RGB inputs")
    return result


def grid(folder, variant, names):
    rows = (folder / f"{variant}.txt").read_text().splitlines()
    result = {}
    for row in rows:
        name, *counts = row.split()
        w, h, patches, emitted = map(int, counts)
        if (
            name in result
            or min(w, h) <= 0
            or w * h != patches
            or patches > 256
            or emitted != patches + h - 1
        ):
            raise ValueError(f"Bad patch grid for {name}")
        result[name] = {"grid_width": w, "grid_height": h, "image_tokens": emitted}
    expected = {Path(s).with_suffix(".bin").name for s in names}
    files = {f.name for f in (folder / f"{variant}.features").iterdir()}
    if files != expected or list(result) != list(names):
        raise ValueError(f"Incomplete or reordered features for {variant}")
    return result


def features(folder, variant, name, layout):
    path = folder / f"{variant}.features" / Path(name).with_suffix(".bin")
    count = layout["grid_width"] * layout["grid_height"]
    if path.stat().st_size != count * WIDTH * 4:
        raise ValueError(f"Unexpected feature length for {path.name}")
    raw = path.read_bytes()
    values = np.frombuffer(raw, "<f4").reshape(count, WIDTH).astype(np.float64)
    if not np.isfinite(values).all() or not (np.linalg.norm(values, axis=1) > 0).all():
        raise ValueError(f"Invalid vectors in {path.name}")
    return values, hashlib.sha256(raw).hexdigest()


def evaluate(folder, archive):
    info = samples(folder, archive)
    layout = grid(folder, "bf16", info)
    for variant in VARIANTS:
        if layout != grid(folder, variant, info):
            raise ValueError(f"Different image grids for {variant}")
    rows = []
    hashes = set()
    for name, fields in info.items():
        reference, base = features(folder, "bf16", name, layout[name])
        hashes.add(base)
        for variant in VARIANTS:
            candidate, digest = features(folder, variant, name, layout[name])
            hashes.add(digest)
            rows.append(
                {
                    **fields,
                    "variant": variant,
                    **layout[name],
                    **compare(reference, candidate),
                    "bf16_sha256": base,
                    "features_sha256": digest,
                }
            )
    if len(hashes) != 3 * len(info):
        raise ValueError("Duplicate feature payload")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "samples", type=Path, help="directory with test-08.rgb to test-11.rgb"
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = evaluate(args.folder, args.samples)
    with args.output.open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for variant in VARIANTS:
        for group in ("ChartQA", "scikit-image", "all"):
            selected = [
                r
                for r in rows
                if r["variant"] == variant and group in ("all", r["group"])
            ]
            cosines = [r["mean_cosine"] for r in selected]
            print(
                variant,
                group,
                len(selected),
                "images",
                sum(r["tokens"] for r in selected),
                "patches",
                "mean cosine",
                np.mean(cosines),
                "lowest image mean",
                min(cosines),
                "mean relative error",
                np.mean([r["relative_error"] for r in selected]),
            )


if __name__ == "__main__":
    main()
