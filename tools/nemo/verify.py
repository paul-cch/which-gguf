"""Decode every converted matrix with gguf-py and repeat the sampled error checks."""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(
    0,
    str(
        Path(
            os.environ.get("WORKDIR", Path(__file__).resolve().parents[2] / ".work")
        ).resolve()
        / "llama.cpp/gguf-py"
    ),
)
import gguf

SOURCE = "6bbdcc3e5c69bc909d19fbd9f7eaaf35096018354398ec723198d932b0b1087b"
T = gguf.GGMLQuantizationType


def check(ok, label):
    if not ok:
        raise ValueError(f"Mismatch in {label}")


def shape(t):
    return tuple(int(size) for size in t.shape[::-1] if size != 1)


def energy(values, weights):
    return np.einsum("ij,ij,j->i", values, values, weights, dtype=np.float64)


def distortion(ref, trial, weights, expected):
    # Independently unpack *all* rows, but compare the cost on the same 192
    # midpoint rows used to select each format. Bound peak temporary storage.
    rows, width = shape(ref)
    check(weights.shape == (width,), ref.name)
    original = ref.data.view("<u2").reshape(rows, width)
    packed = trial.data.reshape(rows, -1)
    noise = np.empty(rows, dtype=np.float64)
    signal = np.empty(rows, dtype=np.float64)
    for start in range(0, rows, 128):
        span = slice(start, start + 128)
        x = (original[span].astype("<u4") << 16).view("<f4").astype(np.float64)
        y = gguf.dequantize(packed[span], trial.tensor_type)
        check(x.shape == y.shape and np.isfinite(y).all(), ref.name)
        noise[span] = energy(x - y, weights)
        signal[span] = energy(x, weights)
    mid = (2 * np.arange(192) + 1) * rows // 384
    measured = noise[mid].sum() / signal[mid].sum()
    check(math.isclose(measured, expected, rel_tol=1e-8), f"{ref.name} sample")
    full = noise.sum() / signal.sum()
    check(math.isfinite(full), f"{ref.name} full distortion")
    return full


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "moments", "scores", "layout", "projector"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with args.source.open("rb") as stream:
        check(hashlib.file_digest(stream, "sha256").hexdigest() == SOURCE, "BF16")
    src = gguf.GGUFReader(args.source)
    out = gguf.GGUFReader(args.projector)
    check(len(src.tensors) == len(out.tensors) == 277, "tensor count")
    notice = out.fields["general.license.notice"].contents().encode("utf-8")
    check(
        hashlib.sha256(notice).hexdigest()
        == "6fe2ba6703c7530629e338d7e6cbb5e31a3bce8140872798fd75f21f2f70d38b",
        "Mistral license",
    )
    for key in src.fields:
        if key.startswith("clip.") or key in (
            "general.license",
            "general.architecture",
            "general.type",
        ):
            check(src.fields[key].contents() == out.fields[key].contents(), key)
    layout = dict(line.split() for line in args.layout.read_text().splitlines())
    with args.scores.open() as stream:
        scores = {
            (row["name"], row["format"]): (
                int(row["bytes"]),
                float(row["weighted_error"]),
            )
            for row in csv.DictReader(stream)
        }
    moments = {}
    with args.moments.open() as stream:
        for line in stream:
            name, _count, width, values = line.split("\t", 3)
            x = np.fromstring(values, dtype=np.float32, sep="\t")
            check(
                x.size == int(width) and np.isfinite(x).all() and (x >= 0).all(), name
            )
            moments[name] = x.astype(np.float64)
    check(len(layout) == len(moments) == 212 and len(scores) == 1060, "input count")
    fixed, decoded = 0, 0
    errors = []
    end = int(out.data_offset)
    for ref, trial in zip(src.tensors, out.tensors, strict=True):
        name = ref.name
        check(name == trial.name and shape(ref) == shape(trial), name)
        check(trial.data_offset == end, f"{name} offset")
        end += int(trial.n_bytes)
        if ref.tensor_type == T.F32:
            check(trial.tensor_type == T.F32, name)
            check(ref.data.tobytes() == trial.data.tobytes(), name)
            fixed += 1
        else:
            kind = layout[name]
            size, expected = scores[name, kind]
            check(
                ref.tensor_type == T.BF16 and trial.tensor_type.name == kind.upper(),
                name,
            )
            check(size == trial.n_bytes, name)
            errors.append(distortion(ref, trial, moments[name], expected))
            decoded += math.prod(shape(ref))
    check(args.projector.stat().st_size == end, "file length")
    check(fixed == 65 and len(errors) == 212, "coverage")
    print(
        f"Identical F32 tensors: {fixed}. Decoded {decoded} weights in {len(errors)} matrices."
    )
    print(
        "All sampled errors agree. Largest full-matrix weighted squared error ratio:",
        max(errors),
    )


if __name__ == "__main__":
    main()
