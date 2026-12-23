"""Measure the Qwen4 projector variants against BF16 without decoding text."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import struct
import subprocess
import tarfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(os.environ.get("WORKDIR", ROOT / ".work")).resolve() / "vision"
RELEASE = "https://files.pythonhosted.org/packages/a1/b4/2528bb43c67d48053a7a649a9666432dc307d66ba02e3a6d5c40f46655df/scikit_image-0.26.0.tar.gz"
ARCHIVE = "f5f970ab04efad85c24714321fcc91613fcb64ef2a892a13167df2f3e59199fa"
IMAGES = {
    "page.png": None,
    "chelsea.png": None,
    "camera.png": None,
    "coins.png": None,
    "text.png": None,
    "rocket.jpg": None,
    "brick.png": None,
    "coffee.png": None,
    "color.png": None,
    "motorcycle_left.png": None,
    "astronaut.png": (1024, 1024),
    "hubble_deep_field.jpg": (1152, 960),
}
MODELS = {
    "qwen": "Unsloth BF16",
    "pad": "Padded BF16",
    "qwen8": "ggml-org Q8_0",
    "q8": "Padded Q8_0",
    "q5": "Padded Q5 mix",
    "q4": "Padded Q4 mix",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def samples(folder):
    archive = HERE / "samples.tar.gz"
    if digest(archive) != ARCHIVE:
        raise ValueError(f"Expected scikit-image 0.26.0 from {RELEASE}")
    inputs = []
    with tarfile.open(archive, "r:gz") as tar:
        for name, size in IMAGES.items():
            raw = tar.extractfile(f"scikit_image-0.26.0/src/skimage/data/{name}").read()
            image = Image.open(io.BytesIO(raw)).convert("RGB")
            if size:
                image = ImageOps.fit(image, size, method=Image.Resampling.LANCZOS)
            path = folder / (name + ".rgb")
            path.write_bytes(struct.pack("<II", *image.size) + image.tobytes())
            inputs.append((name, path, digest(path), image.size))
    return inputs


def compare(ref, candidate):
    x = np.fromfile(ref, "<f4").reshape(-1, 2048).astype("float64")
    y = np.fromfile(candidate, "<f4").reshape(-1, 2048).astype("float64")
    if len(x) != len(y) or len(x) == 0:
        raise ValueError("Unpaired image features")
    norms = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    if np.any(norms == 0):
        raise ValueError("Zero embedding")
    cos = np.sum(x * y, axis=1) / norms
    rel = np.linalg.norm(x - y) / np.linalg.norm(x)
    if (
        not np.all(np.isfinite(cos))
        or not np.isfinite(rel)
        or np.any(abs(cos) > 1 + 1e-10)
    ):
        raise ValueError("Invalid features")
    return {
        "image_tokens": len(x),
        "mean_cosine": float(np.mean(cos)),
        "p05_cosine": float(np.quantile(cos, 0.05)),
        "min_cosine": float(np.min(cos)),
        "relative_l2": float(rel),
        "byte_identical": ref.read_bytes() == candidate.read_bytes(),
    }


def encode(text, model, image, size, output, signature):
    meta = output.with_suffix(".json")
    if output.exists() and meta.exists():
        record = json.loads(meta.read_text())
        if record["signature"] == signature and record["sha256"] == digest(output):
            return
    argv = [HERE / "encode", text, model, image, output]
    with output.with_suffix(".log").open("w") as err:
        result = subprocess.run(
            argv, check=True, stdout=subprocess.PIPE, stderr=err, timeout=3600
        )
    w, h, count, dims = map(int, result.stdout.split())
    if (
        (w, h) != size
        or dims != 2048
        or output.stat().st_size != count * dims * 4
        or count <= 0
    ):
        raise ValueError("Invalid image shape")
    meta.write_text(json.dumps({"signature": signature, "sha256": digest(output)}))


def evaluate(folder, text, variants, phases, output):
    inputs = samples(folder)
    binary = digest(HERE / "encode")
    model_sha = {key: digest(HERE / (key + ".gguf")) for key in variants}
    rows = []
    start = time.monotonic()
    for lo, hi in phases:
        for key in variants:
            path = HERE / (key + ".gguf")
            for name, image, image_sha, size in inputs[lo:hi]:
                dest = folder / f"{key}-{name}.bin"
                ref = folder / f"qwen-{name}.bin"
                signature = [binary, model_sha[key], image_sha, text.name]
                encode(text, path, image, size, dest, signature)
                if key != "qwen":
                    stats = compare(ref, dest)
                    row = {
                        "image": name,
                        "width": size[0],
                        "height": size[1],
                        "rgb_sha256": image_sha,
                        "projector": MODELS[key],
                        "projector_sha256": model_sha[key],
                        "file_bytes": path.stat().st_size,
                        **stats,
                    }
                    rows.append(row)
                    summary = [
                        round(stats["mean_cosine"], 6),
                        round(stats["relative_l2"], 6),
                    ]
                else:
                    summary = []
                print(
                    round(time.monotonic() - start),
                    key,
                    name,
                    dest.stat().st_size // 8192,
                    *summary,
                    flush=True,
                )
    if len(rows) != sum(hi - lo for lo, hi in phases) * (len(variants) - 1):
        raise ValueError("Incomplete evaluation")
    with output.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--text",
        type=Path,
        required=True,
        help="Pinned Qwen4 text GGUF or sparse header",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Run the first three images on BF16 and Q8 files only",
    )
    args = parser.parse_args()
    args.output = args.output or HERE / ("pilot.csv" if args.pilot else "features.csv")
    os.umask(0o077)
    folder = HERE / ("pilot-features" if args.pilot else "features")
    folder.mkdir(exist_ok=True)
    # Compare each variant on the same small group before starting the larger inputs.
    if args.pilot:
        evaluate(
            folder, args.text, ["qwen", "pad", "qwen8", "q8"], [(0, 3)], args.output
        )
    else:
        evaluate(
            folder, args.text, list(MODELS), [(0, 3), (3, 10), (10, 12)], args.output
        )


if __name__ == "__main__":
    main()
