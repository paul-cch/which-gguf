"""Verify the sampled optimum, actual table bytes and stock GGML CPU lookups."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import mmap
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from convert import (
    FINAL,
    HEADER,
    INPUT_SHA,
    LOOKUP_SHA,
    OUTPUT,
    ROWS,
    SOURCE,
    TARGET,
    digest,
    require,
)
from reference import check, ptq, stock

RECORD = np.dtype([("id", "<u4"), ("mx", "u1", SOURCE), ("ptq", "u1", OUTPUT)])
N = 8192
HEADS = 24
DISTINCT = 316912
BATCH = 1024


def inputs(folder, positions):
    manifest = json.loads((folder / "conversion.json").read_bytes())
    raw = positions.read_bytes()
    sample = folder / "sample.bin"
    require(
        manifest["input_sha256"] == INPUT_SHA
        and manifest["positions_sha256"]
        == hashlib.sha256(raw).hexdigest()
        == LOOKUP_SHA
        and manifest["output_bytes"] == FINAL
        and manifest["rows"] == ROWS
        and manifest["sampled_rows"] == DISTINCT
        and manifest["sample_sha256"] == digest(sample)
        and sample.stat().st_size == DISTINCT * RECORD.itemsize,
        "Need complete conversion and paired sample",
    )
    selected = np.frombuffer(raw, "<u4").reshape(2, N, HEADS)
    rows = np.memmap(sample, mode="r", dtype=RECORD)
    ids, index = np.unique(selected.ravel(), return_inverse=True)
    require(np.array_equal(ids, rows["id"]), "Unmatched sample rows")
    return manifest, rows, index.reshape(selected.shape)


def add_errors(sums, ref, proposed, baseline, counts):
    def norm(a):
        return np.einsum("ij,ij->i", a, a, dtype=np.float64)

    ref = ref.reshape(-1, 256).astype(np.float64)
    norm2 = norm(ref)
    err = norm(ref - proposed.reshape(-1, 256))
    std = norm(ref - baseline.reshape(-1, 256))
    for k, v in (("norm", norm2), ("ptq", err), ("stock", std)):
        sums["distinct"][k] += float(v.sum())
        sums["with_repeats"][k] += float(counts @ v)
    return float(err.sum()), float(std.sum())


def compare_cpu(program, table, packed, ids, expected=None, lib=None, counts=None):
    """Use a bounded pipe. Test each real lookup against an independent decoder."""
    sums = {
        k: {"norm": 0.0, "ptq": 0.0, "stock": 0.0} for k in ("distinct", "with_repeats")
    }
    with tempfile.TemporaryFile() as inf:
        inf.write(ids.astype("<u4", copy=False).tobytes())
        inf.seek(0)
        with subprocess.Popen(
            [program, table], stdin=inf, stdout=subprocess.PIPE
        ) as proc:
            try:
                for start in range(0, len(ids), BATCH):
                    block = slice(start, min(start + BATCH, len(ids)))
                    size = block.stop - block.start
                    actual = proc.stdout.read(size * 256 * 4)
                    require(len(actual) == size * 256 * 4, "Truncated lookup output")
                    raw = packed[ids[block]].tobytes()
                    y = ptq(raw)
                    require(
                        np.array_equal(y.ravel(), np.frombuffer(actual, "<f4")),
                        "Incorrect CPU result",
                    )
                    if expected is not None:
                        require(
                            raw == expected["ptq"][block].tobytes(),
                            "Sample differs from mapped table",
                        )
                        x, err, base = check(expected["mx"][block].tobytes(), raw, lib)
                        a, b = add_errors(sums, x, y, stock(lib, x), counts[block])
                        require(
                            math.isclose(a, err, rel_tol=1e-11)
                            and math.isclose(b, base, rel_tol=1e-11),
                            "Score mismatch",
                        )
                    if block.stop % 32768 == 0:
                        print(
                            "Verified", block.stop, "of", len(ids), "rows", flush=True
                        )
                require(
                    not proc.stdout.read(1) and proc.wait(timeout=60) == 0,
                    "GGML lookup failed",
                )
            finally:
                if proc.poll() is None:
                    proc.kill()
    return sums


def audit(folder, positions, program, library):
    m, sample, index = inputs(folder, positions)
    output = folder / TARGET
    require(
        output.stat().st_size == FINAL and digest(output) == m["output_sha256"],
        "Wrong table",
    )
    packed = np.memmap(
        output, mode="r", dtype="u1", offset=HEADER, shape=(ROWS, OUTPUT)
    )
    if hasattr(mmap, "MADV_RANDOM"):
        packed._mmap.madvise(mmap.MADV_RANDOM)
    lib = ctypes.CDLL(str(library.resolve()))
    counts = np.bincount(index.ravel())
    require(len(counts) == DISTINCT and counts.min() >= 1, "Invalid repetition counts")
    sums = compare_cpu(program, output, packed, sample["id"], sample, lib, counts)
    # A separate deterministic sample also checks the first and last file rows.
    rng = np.random.default_rng(1214)
    extra = np.unique(
        np.r_[0, 1, ROWS - 2, ROWS - 1, rng.integers(0, ROWS, size=4096)]
    ).astype("<u4")
    compare_cpu(program, output, packed, extra)
    score = {}
    for key, vals in sums.items():
        score[key] = {
            variant: math.sqrt(vals[variant] / vals["norm"])
            for variant in ["ptq", "stock"]
        }
    return {
        "output_sha256": m["output_sha256"],
        "positions_sha256": LOOKUP_SHA,
        "sample_sha256": m["sample_sha256"],
        "lookup_sha256": digest(program),
        "libggml_base_sha256": digest(library),
        "tokens": N,
        "lookups": index.size,
        "distinct_rows": DISTINCT,
        "optimal_blocks": 2 * DISTINCT,
        "cpu_rows": DISTINCT + len(extra),
        "extra_indices_sha256": hashlib.sha256(extra).hexdigest(),
        "sum_of_squares": sums,
        "relative_rmse": score,
    }


def save(out, result):
    raw = json.dumps(result, sort_keys=True, indent=2, allow_nan=False)
    with out.open("x", encoding="utf-8") as f:
        f.write(raw + "\n")
    print(raw)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "positions", "lookup", "library", "report"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    require(not args.report.exists(), "Use a fresh destination")
    save(
        args.report,
        audit(args.folder, args.positions, args.lookup.resolve(), args.library),
    )
