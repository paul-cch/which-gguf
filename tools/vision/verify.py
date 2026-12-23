"""Recompute every byte of the padded BF16 and Q8_0 tensors with gguf-py."""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(os.environ.get("WORKDIR", ROOT / ".work")).resolve()
HERE = WORK / "vision"
sys.path.insert(0, str(WORK / "llama.cpp/gguf-py"))
import gguf  # noqa: E402 - use gguf-py from the pinned llama.cpp checkout.

T = gguf.GGMLQuantizationType
SOURCE = "db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e"


def check(ok, label):
    if not ok:
        raise ValueError(f"Mismatch in {label}")


def shape(t):
    return tuple(int(x) for x in t.shape[::-1] if x != 1)


def main():
    src = HERE / "qwen.gguf"
    with src.open("rb") as f:
        check(hashlib.file_digest(f, "sha256").hexdigest() == SOURCE, "source")
    source = gguf.GGUFReader(src)
    pad, q8 = [gguf.GGUFReader(HERE / n) for n in ("pad.gguf", "q8.gguf")]
    for model in (pad, q8):
        check(len(model.tensors) == len(source.tensors) == 334, "tensor count")
        check(
            model.fields["clip.vision.feed_forward_length"].contents() == 4352,
            "hidden width",
        )
        for key in source.fields:
            if key.startswith("clip.") and not key.endswith(".feed_forward_length"):
                check(
                    source.fields[key].contents() == model.fields[key].contents(), key
                )

    counts = {"unchanged": 0, "widened": 0, "q8_0": 0}
    for ref, padded, trial in zip(source.tensors, pad.tensors, q8.tensors, strict=True):
        name = ref.name
        check(name == padded.name == trial.name, name)
        expected = tuple(4352 if x == 4304 else x for x in shape(ref))
        check(expected == shape(padded) == shape(trial), name)
        check(ref.tensor_type == padded.tensor_type, name)
        if shape(ref) == expected:
            counts["unchanged"] += 1
        else:
            counts["widened"] += 1

        # Use the original shape to reconstruct the exact bit pattern, including signed zeros.
        dtype = np.uint16 if ref.tensor_type == T.BF16 else np.uint32
        original = ref.data.view(dtype).reshape(shape(ref))
        values = padded.data.view(dtype).reshape(expected)
        if shape(ref) != expected:
            original = np.pad(
                original,
                [(0, y - x) for x, y in zip(shape(ref), expected, strict=True)],
            )
        check(np.array_equal(original, values), f"{name} padding")
        if ref.tensor_type == T.F32:
            check(trial.tensor_type == T.F32, name)
            check(
                np.array_equal(original, trial.data.view(dtype).reshape(expected)), name
            )
            continue
        check(ref.tensor_type == T.BF16 and trial.tensor_type == T.Q8_0, name)
        counts["q8_0"] += 1
        # The C++ conversion and this NumPy implementation use independent quantizers.
        quantized = trial.data.reshape(expected[0], -1)
        for start in range(0, expected[0], 128):
            rows = original[start : start + 128]
            fp32 = (rows.astype(np.uint32) << 16).view(np.float32)
            wanted = gguf.quantize(fp32, T.Q8_0)
            check(
                np.array_equal(quantized[start : start + 128], wanted),
                f"{name} Q8_0 at row {start}",
            )
    check(counts == {"unchanged": 253, "widened": 81, "q8_0": 110}, "tensor roles")
    print("Verified", counts)


if __name__ == "__main__":
    main()
