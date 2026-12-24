"""Compare the decoder to dense Hadamard multiplication and test a second matrix."""

from __future__ import annotations

import json
import time

import numpy as np
from weights import (
    Matrix,
    Q,
    config,
    encode,
    expert_sources,
    library,
    require,
    restore,
    role,
    tensor_name,
    tensors,
)


def dense(packed, row, count):
    # Literal NumPy translation of LoyalAI's unpack.py up to the BF16 cast.
    trits, scales, ratios, signs, levels = packed
    n = signs.size
    start, end = row * n, (row + count) * n
    data = trits[start // 5 : (end + 4) // 5]
    codes = np.stack(
        [(data.astype(np.int16) // 3**k) % 3 for k in range(5)], axis=1
    ).reshape(-1)
    x = (codes[start % 5 : start % 5 + count * n].reshape(-1, 4) - 1).astype(np.float32)
    raw = ratios[start // 16 : end // 16]
    idx = np.stack([(raw >> (2 * i)) & 3 for i in range(4)], axis=1).reshape(-1)
    used = np.maximum(1, (x != 0).sum(axis=1)).astype(np.float32)
    steps = np.clip(1 + levels[idx] / np.sqrt(used), 0.125, 2.0)
    w = x * (scales[start // 256 : end // 256, None] * steps.reshape(-1, 64)).reshape(
        -1, 1
    )
    h = np.ones((1, 1), np.float32)
    for _ in range(9):
        h = np.block([[h, h], [h, -h]])
    return (
        (w.reshape(-1, n) * signs).reshape(-1, 512) @ (h / np.float32(np.sqrt(512)))
    ).reshape(-1, n)


def main():
    lib, spec = library(), config()
    files = expert_sources(0)
    fit, other = Matrix("unsloth"), Matrix("bartowski")
    sums = {}
    maxdiff = 0
    start = time.monotonic()
    for layer in (0, 1, 3, 7, 12, 16, 19, 23, 30, 35, 38, 39):
        for op in ("gate_up", "down"):
            raw = tensors(files, layer, op, spec)
            n = raw[-2].size
            for part in op.split("_"):
                name = tensor_name(layer, part)
                train, test = fit.get(name, 256, n), other.get(name, 256, n)
                for i in (0, 19, 41, 63):
                    _, pos, rows = role(part, i)
                    a = pos + (rows - 32) * ((layer + i * 3) % 17) // 16
                    x = restore(lib, raw, a, 32)
                    ref = dense(raw, a, 32)
                    delta = float(np.max(np.abs(x - ref)))
                    maxdiff = max(delta, maxdiff)
                    require(delta < 1e-5, "Incorrect Hadamard reconstruction")
                    for kind in (Q.IQ2_XXS, Q.IQ2_XS, Q.IQ2_S, Q.Q2_K, Q.Q3_K):
                        for mode in ("uniform", "qwen"):
                            importance = (
                                train[i] if mode == "qwen" else np.ones(n, np.float32)
                            )
                            _, y = encode(lib, x, kind, importance)
                            score = sums.setdefault(
                                (part, kind.name, mode), np.zeros(6, np.float64)
                            )
                            for b, w in enumerate((np.ones(n, np.float32), test[i])):
                                score[b * 3] += np.sum(
                                    (x - y) ** 2 * w, dtype=np.float64
                                )
                                score[b * 3 + 1] += np.sum(x**2 * w, dtype=np.float64)
                                score[b * 3 + 2] += np.sum(x * y * w, dtype=np.float64)
        print("checked", layer, round(time.monotonic() - start, 1), flush=True)
    records = {
        ".".join(key): [v[0] / v[1], v[3] / v[4], v[5] / v[4]]
        for key, v in sums.items()
    }
    print(json.dumps({"max_delta": maxdiff, "scores": records}, allow_nan=False))


if __name__ == "__main__":
    main()
