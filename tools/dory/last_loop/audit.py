"""Reopen a completed Dory conversion and check it against the original header and tensor journal."""

from __future__ import annotations

import argparse
import ctypes as ct
import gc
import hashlib
import json
import math
import re
import tempfile
from collections import Counter
from pathlib import Path

import gguf
import numpy as np
from common import (
    BASE_BYTES,
    BASE_HEAD,
    BASE_HEADER,
    BYTES,
    FILE,
    HEAD,
    OUT_HEADER,
    SOURCE,
    TOTAL,
    Q,
    digest,
    require,
    sha,
)

CHANGED = {"general.name", "general.file_type", "dory2.recurrent_kv_cache_mode"}
ADDED = {
    "general.license",
    "general.license.link",
    "general.description",
    "general.quantized_by",
}
COUNTS = {"Q4_K": 152, "Q5_K": 35, "Q8_0": 281, "F32": 306}
ERRORS = ("squared_norm", "squared_error", "audit_squared_norm", "audit_squared_error")


def metadata(path, size, offset, expected):
    with path.open("rb") as f:
        header = f.read(offset)
    require(
        path.stat().st_size == size and sha(header) == expected,
        "Unexpected header or length",
    )
    reader = gguf.GGUFReader(path)
    require(int(reader.data_offset) == offset, "Unexpected start of data")
    # Compare raw fields, including token, merge and template bytes, without
    # decoding arbitrary token strings as Unicode or converting floats.
    fields = {}
    for key, field in reader.fields.items():
        if key.startswith("GGUF."):
            continue
        start = int(field.offset)
        length = sum(int(p.nbytes) for p in field.parts)
        fields[key] = sha(header[start : start + length])
    require(reader.fields["dory2.num_loops"].contents() == 4, "Expected four loops")
    require(reader.fields["general.architecture"].contents() == "dory2", "Not Dory 2.0")
    mode = reader.fields["dory2.recurrent_kv_cache_mode"].contents()
    require(
        mode == ("last_loop" if size == BYTES else "per_loop"), "Wrong default cache"
    )
    if size == BYTES:
        require(
            reader.fields["general.file_type"].contents() == 15
            and reader.fields["general.license"].contents() == "openmdw-1.1",
            "Incorrect file metadata",
        )
    tensors = []
    pos = offset
    for t in reader.tensors:
        shape = tuple(int(s) for s in t.shape)
        block, encoded = gguf.GGML_QUANT_SIZES[t.tensor_type]
        require(shape[0] % block == 0, "Invalid block size")
        n = math.prod(shape) // block * encoded
        require(
            int(t.data_offset) == pos and int(t.n_bytes) == n and pos % 32 == 0,
            "Invalid tensor offsets or lengths",
        )
        tensors.append((t.name, shape, t.tensor_type, pos, n))
        pos += n
    require(
        pos == size and len(tensors) == len({t[0] for t in tensors}) == 774,
        "Incomplete layout",
    )
    return fields, tensors


def headers(source, target):
    # A cached directory suffices here. Never use the sparse original for inference.
    with source.open("rb") as f:
        raw = f.read(BASE_HEAD)
    require(sha(raw) == BASE_HEADER, "Wrong NVIDIA header")
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "original.gguf"
        with path.open("xb") as f:
            f.write(raw)
            f.truncate(BASE_BYTES)
        a, before = metadata(path, BASE_BYTES, BASE_HEAD, BASE_HEADER)
    gc.collect()
    b, after = metadata(target, BYTES, HEAD, OUT_HEADER)
    gc.collect()
    require(
        set(b) == set(a) | ADDED
        and set(a).isdisjoint(ADDED)
        and {k for k in a if b[k] != a[k]} == CHANGED,
        "Unintended metadata change",
    )
    require(Counter(t[2].name for t in after) == COUNTS, "Wrong type counts")
    for x, y in zip(before, after, strict=True):
        require(x[:2] == y[:2], "Renamed or reshaped tensor")
        require(
            (x[2] == Q.F32 and y[2] == Q.F32)
            or (x[2] == Q.BF16 and y[2] in {Q.Q4_K, Q.Q5_K, Q.Q8_0}),
            "Unexpected type change",
        )
    return (
        before,
        after,
        len(a) - len(CHANGED),
        sum(k.startswith("tokenizer.") for k in a),
    )


def runtime(path):
    lib = ct.CDLL(str(path.resolve()))
    lib.ggml_validate_row_data.argtypes = [ct.c_int, ct.c_void_p, ct.c_size_t]
    lib.ggml_validate_row_data.restype = ct.c_bool
    for q in (Q.Q4_K, Q.Q5_K, Q.Q8_0):
        fn = getattr(lib, "dequantize_row_" + q.name.replace("Q", "q", 1))
        fn.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int64]
        fn.restype = None
    return lib


def verify_rows(lib, data, kind, width):
    block, encoded = gguf.GGML_QUANT_SIZES[kind]
    y = np.frombuffer(data, dtype=np.uint8).reshape((-1, width // block * encoded))
    require(
        lib.ggml_validate_row_data(int(kind), y.ctypes.data, y.nbytes), "Invalid block"
    )
    if kind == Q.F32:
        require(np.isfinite(y.view("<f4")).all(), "Nonfinite F32")
        return 0, 0.0
    # Test the end and middle of each chunk. Conversion already checks the first row.
    idx = sorted({len(y) - 1, len(y) // 2})
    chosen = np.ascontiguousarray(y[idx])
    ref = gguf.quants.dequantize(chosen, kind)
    actual = np.empty((len(idx), width), dtype=np.float32)
    fn = getattr(lib, "dequantize_row_" + kind.name.replace("Q", "q", 1))
    fn(chosen.ctypes.data, actual.ctypes.data, actual.size)
    diff = float(np.max(np.abs(actual - ref)))
    require(np.isfinite(actual).all() and diff < 1e-5, "Decoder mismatch")
    return len(idx), diff


def stats(group):
    s = {k: math.fsum(r[k] for r in group) for k in ERRORS}
    require(s["squared_norm"] > 0, "Zero reference energy")
    weighted = [r for r in group if r["audit_importance"]]
    return {
        "matrices": len(group),
        "parameters": sum(r["count"] for r in group),
        "relative_l2": math.sqrt(s["squared_error"] / s["squared_norm"]),
        "weighted_matrices": len(weighted),
        "weighted_parameters": sum(r["count"] for r in weighted),
        "weighted_relative_l2": math.sqrt(
            s["audit_squared_error"] / s["audit_squared_norm"]
        )
        if s["audit_squared_norm"] > 0
        else None,
        "max_abs_error": max(r["max_abs_error"] for r in group),
    }


def audit(folder, header, ggml):
    target = folder / FILE
    report = json.loads((folder / "conversion.json").read_bytes())
    journal = folder / "tensors.jsonl"
    require(
        report["file"] == FILE
        and report["source_sha256"] == SOURCE
        and report["tensor_records_sha256"] == digest(journal),
        "Wrong conversion records",
    )
    records = [json.loads(v) for v in journal.read_text().splitlines()]
    before, after, preserved, tokenizer = headers(header, target)
    lib = runtime(ggml)
    h = hashlib.sha256()
    checked, peak = 0, 0.0
    with target.open("rb") as f:
        h.update(f.read(HEAD))
        for i, (src, dst, row) in enumerate(zip(before, after, records, strict=True)):
            name, shape, kind, pos, size = dst
            require(
                (i, name, shape, kind.name, pos, size, src[-1], math.prod(shape))
                == (
                    row["index"],
                    row["name"],
                    tuple(row["shape"]),
                    row["type"],
                    row["offset"],
                    row["bytes"],
                    row["input_bytes"],
                    row["count"],
                ),
                "Tensor journal mismatch",
            )
            require(
                f.tell() == pos and re.fullmatch("[0-9a-f]{64}", row["input_sha256"]),
                "Bad source record",
            )
            if kind == Q.F32:
                require(row["input_sha256"] == row["sha256"], "Modified F32 tensor")
            else:
                require(
                    all(
                        math.isfinite(row[k]) and row[k] >= 0
                        for k in (*ERRORS, "max_abs_error")
                    )
                    and row["audit_importance"] == (row["audit_squared_norm"] > 0),
                    "Invalid error",
                )
            each = hashlib.sha256()
            height = math.prod(shape[1:])
            stride = size // height
            require(stride * height == size, "Unexpected stride")
            for j in range(0, height, 256):
                n = stride * min(256, height - j)
                data = f.read(n)
                require(len(data) == n, "Incomplete tensor")
                h.update(data)
                each.update(data)
                count, diff = verify_rows(lib, data, kind, shape[0])
                checked += count
                peak = max(peak, diff)
            require(
                each.hexdigest() == row["sha256"], "Tensor checksum mismatch: " + name
            )
    require(
        h.hexdigest() == report["sha256"]
        and report["bytes"] == BYTES
        and report["parameters"] == sum(x["count"] for x in records) == TOTAL,
        "Wrong model digest or size",
    )
    group = [r for r in records if r["type"] != "F32"]
    require(
        report["quantized_tensors"] == len(group) == 468
        and report["decoder_rows"] == sum(r["decoder_rows"] for r in group)
        and report["decoder_max_abs_diff"] < 1e-5
        and all(
            math.isclose(
                math.fsum(r[k] for r in group), report["summary"][k], rel_tol=1e-10
            )
            for k in ERRORS
        ),
        "Unverified aggregate error",
    )
    return {
        "file": FILE,
        "bytes": BYTES,
        "sha256": h.hexdigest(),
        "input_sha256": SOURCE,
        "preserved_metadata": preserved,
        "preserved_tokenizer_fields": tokenizer,
        "modified_metadata": sorted(CHANGED),
        "new_metadata": sorted(ADDED),
        "tensors_by_format": COUNTS,
        "checked_tensor_hashes": len(records),
        "parameters": TOTAL,
        "decoder_samples_on_readback": checked,
        "decoder_max_abs_diff_on_readback": peak,
        "calibrated_matrices": sum(r["encoder_importance"] for r in group),
        "reconstruction": stats(group),
        "by_format": {
            k: stats([r for r in group if r["type"] == k]) for k in COUNTS if k != "F32"
        },
        "scope": "Weight reconstruction relative to NVIDIA BF16. Weighted results cover only matrices with 3-loop moments. Neither error is a task score.",
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument(
        "original", type=Path, help="NVIDIA BF16 file or its first 7,917,024 bytes"
    )
    cli.add_argument("ggml", type=Path, help="libggml-base.so from the pinned fork")
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    require(not args.output.exists(), "Use a fresh output")
    result = audit(args.folder, args.original, args.ggml)
    with args.output.open("x") as out:
        json.dump(result, out, sort_keys=True, indent=2, allow_nan=False)
        out.write("\n")
    print(
        result["sha256"],
        result["decoder_samples_on_readback"],
        "rows",
        result["reconstruction"],
    )
