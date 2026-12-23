"""Compare image token vectors with the BF16 projector on four held-out inputs."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

WIDTH = 6656
LABELS = ["page.png", "chelsea.png", "camera.png", "hubble_deep_field.jpg"]
VARIANTS = ["int4", "compact", "wide"]


def compare(reference, candidate):
    if reference.shape != candidate.shape or not len(reference):
        raise ValueError("Unpaired image tokens")
    lengths = np.linalg.norm(reference, axis=1) * np.linalg.norm(candidate, axis=1)
    if not np.all(np.isfinite(lengths)) or np.any(lengths == 0):
        raise ValueError("Unexpected embedding")
    cosine = np.sum(reference * candidate, axis=1) / lengths
    relative = np.linalg.norm(reference - candidate) / np.linalg.norm(reference)
    if not np.isfinite(relative) or not np.all(np.abs(cosine) <= 1 + 1e-10):
        raise ValueError("Invalid similarity")
    return {
        "tokens": len(cosine),
        "mean_cosine": float(np.mean(cosine)),
        "p05_cosine": float(np.quantile(cosine, 0.05)),
        "min_cosine": float(np.min(cosine)),
        "relative_error": float(relative),
    }


def load(path):
    if path.stat().st_size % (4 * WIDTH):
        raise ValueError("Incomplete feature file")
    return np.fromfile(path, "<f4").reshape(-1, WIDTH).astype(np.float64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = []
    for i, label in enumerate(LABELS, start=8):
        stem = f"test-{i:02}"
        rgb = (args.folder / f"{stem}.rgb").read_bytes()
        reference = load(args.folder / f"bf16-{stem}.bin")
        for key in VARIANTS:
            candidate = load(args.folder / f"{key}-{stem}.bin")
            rows.append(
                {
                    "image": label,
                    "rgb_sha256": hashlib.sha256(rgb).hexdigest(),
                    "variant": key,
                    **compare(reference, candidate),
                }
            )
    with args.output.open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for key in VARIANTS:
        values = [r for r in rows if r["variant"] == key]
        print(
            key,
            "images",
            len(values),
            "image-weighted mean cosine",
            np.mean([r["mean_cosine"] for r in values]),
            "worst image mean",
            min(r["mean_cosine"] for r in values),
        )


if __name__ == "__main__":
    main()
