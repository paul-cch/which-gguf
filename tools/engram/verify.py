"""Cross-check packed Qwen4 PLE rows against NumPy and llama.cpp's stock encoders."""

from __future__ import annotations

import argparse
import ctypes as ct
import json
import os
import struct
import subprocess
from pathlib import Path

import numpy as np
from convert import (
    FORMATS,
    HEADER,
    HEADER_SHA,
    HERE,
    ROWS,
    SAMPLE_STRIDE,
    SHA,
    encode,
    hash_bytes,
    output,
    save,
    sha,
)


def bf16(blob):
    bits = np.frombuffer(blob, "<u2").astype("<u4") << 16
    return bits.view("<f4").reshape(-1, 128)


def unpack(name, packed):
    """Use the inverse of the byte packing, independent of ggml's dequantizer."""
    if name == "Q2_0":
        blocks = packed.reshape(-1, 18)
        d = blocks[:, :2].copy().view("<f2").astype(np.float32)
        levels = (blocks[:, 2:, None] >> np.arange(0, 8, 2)) & 3
        return ((levels.reshape(-1, 64).astype(np.float32) - 1) * d).reshape(-1, 128)
    if name != "PTQ1_0":
        raise ValueError("Unknown format")
    d = packed[:, 26:].copy().view("<f2").astype(np.float32)
    # The encoder stores ceil(256 * word / 243). Recover the base-3 word
    # directly, then undo the three transpositions within each row.
    words = packed[:, :26].astype(np.int32) * 243 // 256
    if np.any((words * 256 + 242) // 243 != packed[:, :26]) or np.any(
        words[:, -2:] % 3
    ):
        raise ValueError("Noncanonical trit byte")
    pieces = []
    for start, end, digits in ((0, 16, 5), (16, 24, 5), (24, 26, 4)):
        w = words[:, start:end]
        pieces.extend((w // 3 ** (4 - j)) % 3 for j in range(digits))
    return (np.concatenate(pieces, axis=1).astype(np.float32) - 1) * d


def native(lib, name, values, packed):
    """Call the upstream reference encoder and decoder on contiguous buffers."""
    source = np.ascontiguousarray(values, np.float32)
    stream = np.ascontiguousarray(packed, np.uint8)
    stock = np.empty_like(stream)
    quant = getattr(lib, "quantize_row_" + name.lower() + "_ref")
    dequant = getattr(lib, "dequantize_row_" + name.lower())
    for func in (quant, dequant):
        func.restype = None
        func.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int64]
    quant(source.ctypes.data, stock.ctypes.data, source.size)
    decoded = np.empty_like(source)
    for data in (stream, stock):
        dequant(data.ctypes.data, decoded.ctypes.data, source.size)
        if not np.array_equal(unpack(name, data), decoded):
            raise ValueError("NumPy and ggml disagree")
    return decoded


def optimum(name, x):
    """Independent exhaustive sweep of all scale breakpoints, in vector form."""
    width = 64 if name == "Q2_0" else 128
    blocks = x.reshape(-1, width).astype(np.float64)
    mag = abs(blocks)
    energy = (mag * mag).sum(axis=1)
    if width == 128:
        dot = np.cumsum(np.sort(mag, axis=1)[:, ::-1], axis=1)
        return energy - (dot * dot / np.arange(1, width + 1)).max(axis=1)
    best = np.zeros(len(blocks))
    for sign in (-1, 1):
        extra = np.where(blocks * sign > 0, mag, 0)
        order = np.argsort(-np.concatenate((3 * mag, extra), axis=1), axis=1)
        delta = np.take_along_axis(np.concatenate((mag, extra), axis=1), order, axis=1)
        dot = np.cumsum(delta, axis=1)
        norm = np.cumsum(np.where(order < width, 1, 3), axis=1)
        best = np.maximum(best, np.max(dot * dot / norm, axis=1))
    return (energy - best).reshape(-1, 2).sum(axis=1)


def score(x, y):
    x, y = x.astype(np.float64), y.astype(np.float64)
    e = np.square(x - y).sum(axis=1)
    xx = np.square(x).sum(axis=1)
    yy = np.square(y).sum(axis=1)
    dot = (x * y).sum(axis=1)
    return np.stack((xx, yy, dot, e), axis=1)


def compare(lib, values, streams):
    parts = {name: {"fitted": [], "reference": []} for name in FORMATS}
    for i in range(0, len(values), 512):
        x = values[i : i + 512]
        for name in FORMATS:
            data = streams[name][i : i + len(x)]
            if data.shape != (len(x), FORMATS[name][1]) or data.dtype != np.uint8:
                raise ValueError("Bad sample layout")
            y = unpack(name, data)
            ref = native(lib, name, x, data)
            actual = score(x, y)
            lower = optimum(name, x)
            # Round the optimal scale to FP16 and reassign codes. For normal
            # scales the excess SSE is bounded by the squared rounding error.
            error = actual[:, 3] - lower
            if (
                not np.isfinite(actual).all()
                or np.any(error < -1e-12 * actual[:, 0])
                or np.any(error > 2.5e-7 * actual[:, 0] + 128 * (2**-24) ** 2)
            ):
                raise ValueError("Unexpected distance from continuous optimum")
            parts[name]["fitted"].append(actual)
            parts[name]["reference"].append(score(x, ref))
    return {
        name: {method: np.concatenate(samples) for method, samples in methods.items()}
        for name, methods in parts.items()
    }


def summarize(rows):
    xx, yy, dot, err = rows.T
    valid = xx > 0
    nonzero = valid & (yy > 0)
    rel = np.sqrt(err[valid] / xx[valid])
    cosine = dot[nonzero] / np.sqrt(xx[nonzero] * yy[nonzero])
    return {
        "rows": len(xx),
        "zero_source_rows": int((~valid).sum()),
        "zero_decoded_rows": int((yy == 0).sum()),
        "relative_rmse": float(np.sqrt(err.sum() / xx.sum())),
        "row_relative_rmse_median": float(np.median(rel)),
        "row_relative_rmse_p95": float(np.percentile(rel, 95)),
        "row_cosine_mean": float(cosine.mean()),
        "row_cosine_p05": float(np.percentile(cosine, 5)),
    }


def self_test(lib):
    rng = np.random.default_rng(42)
    rows = np.stack(
        [
            np.zeros(128),
            np.ones(128),
            -np.ones(128),
            np.tile([0, 1, -1, 2], 32),
            np.tile([0, -1, 1, -2], 32),
            np.tile([1, 3, -1, -3, 0, 0, 0, 0], 16),
            np.eye(1, 128)[0],
            *rng.integers(-4, 5, size=(128, 128)),
            *rng.normal(size=(1024, 128)),
        ]
    ).astype("<f4")
    raw = (rows.view("<u4") >> 16).astype("<u2").tobytes()
    binary = HERE / "encode"
    packed, _ = encode(raw, binary)
    streams = {
        n: np.frombuffer(s, np.uint8).reshape(len(rows), -1) for n, s in packed.items()
    }
    result = compare(lib, bf16(raw), streams)
    for name in FORMATS:
        if result[name]["fitted"][:3, 3].any():
            raise ValueError("Constant cases failed")
    if result["Q2_0"]["fitted"][3:5, 3].any():
        raise ValueError("Four-level blocks must round-trip with either sign")
    for bad in (b"", raw[:255], struct.pack("<H", 0x7F80) + raw[2:256]):
        if not subprocess.run(
            [binary], input=bad, check=False, capture_output=True, timeout=5
        ).returncode:
            raise ValueError("Invalid input accepted")
    print("Validated", len(rows), "synthetic rows and rejected malformed data")


def verify(lib):
    meta = json.loads((HERE / "encoding.json").read_bytes())
    samples = HERE / "sample.bf16"
    if meta["source_sha256"] != SHA or sha(samples) != meta["sample_sha256"]:
        raise ValueError("Source or reference sample changed")
    values = bf16(samples.read_bytes())
    if len(values) != len(range(0, ROWS, SAMPLE_STRIDE)):
        raise ValueError("Unexpected sample length")
    streams = {}
    for name, (type_id, width) in FORMATS.items():
        path = output(name)
        if (
            path.stat().st_size != HEADER + width * ROWS
            or sha(path) != meta["sha256"][name]
        ):
            raise ValueError("Changed output")
        with path.open("rb") as f:
            header = f.read(HEADER)
        if (
            struct.unpack_from("<I", header, 161)[0] != type_id
            or hash_bytes(header[:161] + struct.pack("<I", 30) + header[165:])
            != HEADER_SHA
        ):
            raise ValueError("Unexpected GGUF header")
        raw = np.memmap(path, "u1", "r", offset=HEADER, shape=(ROWS, width))
        streams[name] = raw[::SAMPLE_STRIDE].copy()
        del raw
    report = {
        "source_sha256": SHA,
        "sample_sha256": meta["sample_sha256"],
        "sha256": meta["sha256"],
        "stride": SAMPLE_STRIDE,
        "first_row": 0,
        "sample": {
            name: {method: summarize(rows) for method, rows in result.items()}
            for name, result in compare(lib, values, streams).items()
        },
        "all_rows": {
            "rows": meta["totals"]["rows"],
            "relative_rmse": meta["relative_rmse"],
            "negative_q2_scales": meta["totals"]["negative_scales"],
        },
    }
    save(HERE / "verification.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--self-test", action="store_true", help="Run synthetic checks only"
    )
    args = cli.parse_args()
    folder = Path(os.environ.get("LLAMA_LIB_DIR", HERE.parent / "build/bin")).resolve()
    library = ct.CDLL(str(folder / "libggml-base.so"))
    self_test(library)
    if not args.self_test:
        verify(library)
