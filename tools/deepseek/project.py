"""Measure the change in the ungated Engram keys and values for a fixed text."""

from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path

import numpy as np
from audit import HEADS, N, inputs, save
from convert import LOOKUP_SHA, digest, require
from reference import mxfp8, ptq, stock
from weights import MATRIX_BYTES, OFFSETS, PAYLOAD_SHA

LAYERS = (1, 14)
WIDTH = 256
FEATURES = HEADS * WIDTH
SPLITS = (("keys", 0, 20480), ("values", 20480, 25600))
METHODS = ("stock", "ptq")
BATCH = 1024
TILE = 512


def decode(sample, idx, lib):
    """Expand repeated rows in token and head order. Bound dequantization buffers."""
    n = len(idx)
    result = np.empty((3, n, FEATURES), dtype=np.float32)
    for start in range(0, n, 32):
        stop = min(start + 32, n)
        rows = sample[idx[start:stop].ravel()]
        x = mxfp8(rows["mx"].tobytes())
        y = stock(lib, x)
        z = ptq(rows["ptq"].tobytes())
        for dest, vals in zip(result, (x, y, z)):
            dest[start:stop] = vals.reshape(stop - start, FEATURES)
    return result


def accumulate(inputs, matrix, tile):
    """Four totals per candidate and position. Never retain full activations."""
    n = inputs.shape[1]
    require(
        inputs.shape == (3, n, matrix.shape[1]) and inputs.dtype == np.float32,
        "Wrong input layout",
    )
    require(matrix.dtype == np.dtype("<u2") and tile > 0, "Need BF16 weights")
    totals = np.zeros((2, n, 4), dtype=np.float64)

    def dot(a, b):
        return np.einsum("ij,ij->i", a, b, dtype=np.float64)

    for j in range(0, len(matrix), tile):
        w = (matrix[j : j + tile].astype("<u4") << 16).view("<f4")
        # A single SGEMM call for all three encodings with identical columns.
        z = inputs.reshape(3 * n, -1) @ w.T
        require(z.dtype == np.float32 and np.isfinite(z).all(), "Nonfinite projection")
        ref, baseline, proposed = z.reshape(3, n, -1)
        norm = dot(ref, ref)
        for t, y in zip(totals, (baseline, proposed)):
            diff = y.astype(np.float64) - ref
            t[:, 0] += norm
            t[:, 1] += dot(y, y)
            t[:, 2] += dot(ref, y)
            t[:, 3] += dot(diff, diff)
    return totals


def score(totals):
    norm, other, inner, err = totals.T
    valid = (norm > 0) & (other > 0)
    require(
        np.isfinite(totals).all() and (err >= 0).all() and norm.sum() > 0,
        "Invalid totals",
    )
    cosine = inner[valid] / np.sqrt(norm[valid] * other[valid])
    require(np.all(np.abs(cosine) <= 1 + 1e-10), "Invalid cosine")
    return {
        "vectors": len(norm),
        "excluded_cosines": int((~valid).sum()),
        "median_cosine": float(np.median(cosine)) if len(cosine) else None,
        "relative_rmse": float(np.sqrt(err.sum() / norm.sum())),
        "squared_error": float(err.sum()),
        "reference_squares": float(norm.sum()),
    }


def summarize(arrays):
    out = {}
    for key, a in arrays.items():
        out[key] = {method: score(vals) for method, vals in zip(METHODS, a)}
    return out


def evaluate(folder, positions, matrices, library, audit):
    m, sample, index = inputs(folder, positions)
    report = json.loads(audit.read_bytes())
    require(
        report["output_sha256"] == m["output_sha256"]
        and report["sample_sha256"] == m["sample_sha256"]
        and report["positions_sha256"] == LOOKUP_SHA
        and report["optimal_blocks"] == len(sample) * 2
        and report["libggml_base_sha256"] == digest(library),
        "Run the paired row audit first",
    )
    require(
        matrices.stat().st_size == 2 * MATRIX_BYTES and digest(matrices) == PAYLOAD_SHA,
        "Unexpected projection matrices",
    )
    lib = ctypes.CDLL(str(library.resolve()))
    w = np.memmap(matrices, mode="r", dtype="<u2", shape=(2, 25600, FEATURES))
    result = {}
    all_layers = {}
    for i, layer in enumerate(LAYERS):
        parts = {k: np.zeros((2, N, 4)) for k, _, _ in SPLITS}
        for start in range(0, N, BATCH):
            rows = slice(start, min(start + BATCH, N))
            x = decode(sample, index[i, rows], lib)
            for name, lo, hi in SPLITS:
                parts[name][:, rows] = accumulate(x, w[i, lo:hi], TILE)
            print("Projected layer", layer, "through position", rows.stop, flush=True)
            del x
        result[str(layer)] = summarize(parts)
        for k, vals in parts.items():
            all_layers.setdefault(k, []).append(vals)
    result["pooled"] = summarize(
        {k: np.concatenate(v, axis=1) for k, v in all_layers.items()}
    )
    return {
        "outputs": result,
        "matrix_offsets": OFFSETS,
        "matrix_sha256": PAYLOAD_SHA,
        "sample_sha256": m["sample_sha256"],
        "positions_sha256": LOOKUP_SHA,
        "output_sha256": m["output_sha256"],
        "lookup_report_sha256": digest(audit),
        "tokens": N,
        "per_token": {
            "heads": HEADS,
            "row_width": WIDTH,
            "keys": 20480,
            "values": 5120,
        },
        "numpy": np.__version__,
        "precision": "float32 projection, float64 error and cosine reductions",
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "positions", "matrices", "library", "audit", "report"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    require(not args.report.exists(), "Use a fresh destination")
    save(
        args.report,
        evaluate(args.folder, args.positions, args.matrices, args.library, args.audit),
    )
