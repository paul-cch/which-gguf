"""Export position-by-position comparisons for three public-domain example photos."""

from __future__ import annotations

import csv
import json
import struct

import numpy as np
from evaluate import HERE, MODELS, ROOT, digest
from PIL import Image

PHOTOS = {
    "astronaut": "astronaut.png",
    "camera": "camera.png",
    "hubble": "hubble_deep_field.jpg",
}
OUT = ROOT / "docs" / "qwen4-vision"


def vectors(folder, image, key, tokens, source):
    path = folder / f"{key}-{image}.bin"
    record = json.loads(path.with_suffix(".json").read_bytes())
    if record["sha256"] != digest(path) or record["signature"][2] != source:
        raise ValueError(f"{key} features or image changed")
    values = np.fromfile(path, dtype="<f4").reshape(tokens, 2048).astype("float64")
    return values, record["signature"][1]


def export(folder, slug, image, measurements):
    path = folder / (image + ".rgb")
    source = digest(path)
    pixels = path.read_bytes()
    w, h = struct.unpack_from("<II", pixels)
    # Qwen3VL merger in b13638. The position loop traverses 2 x 2 patch
    # groups in row-major order. Each patch is 16 x 16 pixels.
    if w % 32 or h % 32 or len(pixels) != 8 + w * h * 3:
        raise ValueError("Only export inputs at an exact multiple of the merger grid")
    tokens = w * h // (32 * 32)
    reference, _ = vectors(folder, image, "qwen", tokens, source)
    norms = np.linalg.norm(reference, axis=1)
    output = {"cols": w // 32, "rows": h // 32, "models": {}}
    for key, name in MODELS.items():
        if key == "qwen":
            continue
        variant, sha = vectors(folder, image, key, tokens, source)
        cos = np.sum(reference * variant, axis=1) / (
            norms * np.linalg.norm(variant, axis=1)
        )
        row = measurements[image, name]
        if (
            row["projector_sha256"] != sha
            or row["rgb_sha256"] != source
            or int(row["image_tokens"]) != tokens
            or abs(cos.mean() - float(row["mean_cosine"])) > 1e-10
            or abs(cos.min() - float(row["min_cosine"])) > 1e-10
        ):
            raise ValueError("Feature map does not match the paired experiment")
        output["models"][key] = np.clip(cos, -1, 1).round(8).tolist()
    photo = Image.frombytes("RGB", (w, h), pixels[8:])
    # Downsample the preview only. All compared embeddings came from the
    # original evaluation inputs, identified by rgb_sha256 in the CSV.
    if w > 600:
        photo = photo.resize((w // 2, h // 2), Image.Resampling.LANCZOS)
    photo.save(OUT / (slug + ".webp"), quality=90, method=6)
    return output


def main():
    OUT.mkdir(exist_ok=True)
    with (ROOT / "data/qwen4-vision-features.csv").open(newline="") as src:
        measurements = {(r["image"], r["projector"]): r for r in csv.DictReader(src)}
    records = {
        slug: export(HERE / "features", slug, image, measurements)
        for slug, image in PHOTOS.items()
    }
    (OUT / "maps.json").write_text(
        json.dumps(records, separators=(",", ":"), allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
