"""Cross-check GGML with NumPy and float64 error sums on each kind of matrix."""

import argparse
from pathlib import Path

import gguf
import numpy as np
from common import BASE_HEAD, Q, encode, importance, library, prepare, require


def check(args):
    with args.source.open("rb") as f:
        head = f.read(BASE_HEAD)
    _, before, after = prepare(head, args.header, None)
    a, b = importance(args.matrices, before)
    print("Calibration", len(a), len(b), "audit", len(before), "tensors")
    lib = library(args.library)
    seed = np.random.default_rng(42)
    verify = set()
    for v in after:
        if v.kind == Q.F32:
            continue
        key = (v.kind, v.shape[0], v.name in a, v.name in b)
        if key in verify:
            continue
        verify.add(key)
        n = 17
        x = seed.standard_normal((n, v.shape[0]), dtype=np.float32) * 0.1
        base = (x.view(np.uint32) >> 16).astype(np.uint16)
        origin = (base.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
        payload, stats, err = encode(
            lib, base.tobytes(), v.kind, n, v.shape[0], a.get(v.name), b.get(v.name)
        )
        ref = gguf.quants.dequantize(
            np.frombuffer(payload, dtype=np.uint8).reshape((n, -1)), v.kind
        )
        weight = b.get(v.name, 0)
        sq = (origin - ref) ** 2
        compare = [
            (origin**2).sum(),
            sq.sum(),
            (origin**2 * weight).sum(),
            (sq * weight).sum(),
            np.sqrt(sq.max()),
        ]
        require(
            np.allclose(compare, stats, rtol=1.0e-6, atol=1.0e-7),
            "Incorrect error sums for " + v.name,
        )
        print(
            "Paired float64 comparison",
            v.kind.name,
            v.shape[0],
            v.name in a,
            v.name in b,
            "OK",
            err,
        )
    print("Validated", len(verify), "paths")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "header", "library", "matrices"):
        parser.add_argument(name, type=Path)
    check(parser.parse_args())
