"""Independent MXFP8 and PTQ1_0 checks for the DeepSeek Engram conversion."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import math
from pathlib import Path

import numpy as np
from convert import HEADER, OUTPUT, SOURCE, convert, header, require


def mxfp8(data):
    groups = np.frombuffer(data, np.uint8).reshape(-1, 33)
    power = groups[:, 0].astype(np.int32) - 127
    codes = groups[:, 1:]
    exp = ((codes & 127) >> 3).astype(np.int32)
    require(np.max(codes & 127) < 127 and np.max(power) < 128, "Non-finite MXFP8")
    mag = (codes & 7).astype(np.float32) / 8 + (exp != 0)
    signed = np.where(codes < 128, mag, -mag)
    return np.ldexp(signed, power[:, None] + np.maximum(exp, 1) - 7).reshape(-1, 128)


def ptq(data):
    packed = np.frombuffer(data, np.uint8).reshape(-1, 28)
    scales = packed[:, 26:].copy().view("<f2").astype(np.float32)
    words = packed[:, :26].astype(np.int32) * 243 // 256
    require(
        np.array_equal((words * 256 + 242) // 243, packed[:, :26])
        and not (words[:, -2:] % 3).any(),
        "Noncanonical block",
    )
    pieces = []
    for lo, hi, n in [(0, 16, 5), (16, 24, 5), (24, 26, 4)]:
        pieces.extend((words[:, lo:hi] // 3 ** (4 - j)) % 3 for j in range(n))
    codes = np.concatenate(pieces, axis=1).astype(np.float32) - 1
    return codes * scales


def optimum(data):
    # The best k active codes retain the k largest magnitudes. Evaluate all
    # 128 counts and zero, rounding each active mean to the nearest half.
    x = np.abs(data.astype(np.float64))
    sums = np.cumsum(np.sort(x, axis=1)[:, ::-1], axis=1)
    n = np.arange(1, 129, dtype=np.float64)
    d = (sums / n).astype(np.float16).astype(np.float64)
    score = d * (2 * sums - n * d)
    return np.sum(x * x, axis=1) - np.maximum(0, np.max(score, axis=1))


def stock(lib, x):
    source = np.ascontiguousarray(x, dtype=np.float32)
    stock_buf = np.empty((source.size // 128, 28), np.uint8)
    quant = lib.quantize_row_ptq1_0_ref
    quant.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    quant.restype = None
    quant(source.ctypes.data, stock_buf.ctypes.data, source.size)
    return ptq(stock_buf)


def check(data, packed, lib):
    require(len(data) // SOURCE * OUTPUT == len(packed), "Unexpected output length")
    x = mxfp8(data)
    y = ptq(packed)
    expected = optimum(x)
    observed = np.sum((x.astype(np.float64) - y) ** 2, axis=1)
    require(np.allclose(observed, expected, atol=1e-13, rtol=1e-11), "Suboptimal block")
    reference = stock(lib, x)
    upstream = np.sum((x.astype(np.float64) - reference) ** 2, axis=1)
    require((observed <= upstream + 1e-12).all(), "Worse than stock on a block")
    return x, observed.sum(), upstream.sum()


def pilot(program, library, mx, bf):
    raw = mx.read_bytes()
    require(
        hashlib.sha256(raw).hexdigest()
        == "1140376b7f9075f0ddd96cb0438e22f68a443dd8ac91cbfc92db6cd3ea77f322",
        "Wrong MXFP8 pilot rows",
    )
    full = bf.read_bytes()
    require(
        hashlib.sha256(full).hexdigest()
        == "be1f6a3f5db652c51d94db38d9e58112c0b85519f3aadc77cb08b098e70a126c",
        "Wrong BF16 pilot rows",
    )
    lib = ctypes.CDLL(str(library.resolve()))
    header(raw[:HEADER])
    out, stats = convert(raw[HEADER:], program.resolve())
    a = b = norm = 0
    for i in range(0, 8192, 512):
        data = raw[HEADER + i * SOURCE : HEADER + (i + 512) * SOURCE]
        packed = out[i * OUTPUT : (i + 512) * OUTPUT]
        x, err, ref = check(data, packed, lib)
        bf16 = np.frombuffer(full, "<u2", count=512 * 256, offset=HEADER + i * 512)
        y = (bf16.astype("<u4") << 16).view("<f4")
        require(np.array_equal(x.ravel(), y), "Source disagrees with BF16")
        a += err
        b += ref
        norm += np.sum(x.astype(np.float64) ** 2)
    require(
        math.isclose(a, stats["error"], rel_tol=1e-10)
        and math.isclose(norm, stats["squares"], rel_tol=1e-10),
        "Pilot totals changed",
    )
    print(
        "BF16 values matched",
        8192 * 256,
        "blocks checked",
        8192 * 2,
        "relative RMSE",
        math.sqrt(a / norm),
        "stock",
        math.sqrt(b / norm),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("encoder", "library", "mxfp8", "bf16"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    pilot(args.encoder, args.library, args.mxfp8, args.bf16)
