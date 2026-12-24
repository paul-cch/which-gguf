"""Write a standard llama.cpp GGUF directly from the packed Puli checkpoint."""

from __future__ import annotations

import argparse
import ctypes as ct
import fcntl
import hashlib
import json
import os
import shutil
import sys
import time
from itertools import groupby
from pathlib import Path

import ml_dtypes
import numpy as np
from model import (
    CREDIT,
    NAME,
    REV,
    WORK,
    Q,
    fetch,
    header,
    inputs,
    sha,
    source_directory,
    tensors,
)
from safetensors import safe_open


def kernel():
    fn = ct.CDLL(str(WORK / "pack.so")).puli_rows
    ptr = ct.c_void_p
    fn.argtypes = [ptr] * 4 + [ct.c_int] * 7 + [ptr, ct.c_size_t, ptr, ptr]
    fn.restype = ct.c_int
    return fn


def array(handle, key, shape, dtype):
    values = handle.get_tensor(key)
    if values.shape != shape or values.dtype != dtype or not values.flags.c_contiguous:
        raise ValueError(f"Unexpected tensor layout: {key}")
    return values


def norm(t, weights, aux):
    if t.layer is None:
        return array(weights, t.src, t.shape, ml_dtypes.bfloat16).astype(np.float32)
    if t.src in ("q_norm.weight", "k_norm.weight"):
        return np.full(t.shape, 3.87 if t.src.startswith("q_") else 1.0, np.float32)
    val = array(aux, f"{t.layer}.{t.src}", t.shape, ml_dtypes.bfloat16)
    return val.astype(np.float32) + 1.0


class Projection:
    def __init__(self, t, weights, aux):
        self.tensor = t
        rows, width = t.shape
        key = t.src
        prefix = f"{t.layer}.{key}" if t.layer is not None else key
        extra = aux if t.layer is not None else weights
        self.diag = array(extra, prefix + ".d", (width,), np.float16).astype(np.float32)
        self.gains = None
        if key + ".g" in weights.keys():
            self.bits = 2
            self.codes = array(
                weights, key + ".q", ((rows * width + 4) // 5,), np.uint8
            )
            self.gains = array(weights, key + ".g", (rows, width // 64), np.uint8)
            scale = array(aux, prefix + ".s", (rows, width // 128), np.uint8).astype(
                np.float32
            )
            ref = array(weights, key + ".r", (rows, 1), np.float16).astype(np.float32)
            self.scales = np.exp2((scale - 128) / 24) * ref
        else:
            codes = weights.get_tensor(key + ".q")
            signed = codes.dtype == np.int8
            self.bits = 8 if signed else (3 if "embed_tokens" in key else 4)
            if (
                not codes.flags.c_contiguous
                or codes.dtype not in (np.int8, np.uint8)
                or codes.shape != (rows, width * self.bits // 8)
            ):
                raise ValueError(f"Unexpected codes in {key}")
            self.codes = codes
            self.scales = array(
                extra, prefix + ".s", (rows, width // 64), np.float16
            ).astype(np.float32)
        if not (np.isfinite(self.scales).all() and np.isfinite(self.diag).all()):
            raise ValueError(f"Nonfinite input in {key}")

    def pack(self, fn, first, count, stats, inspect=False):
        t = self.tensor
        rows, width = t.shape
        dst = np.empty((count, t.nbytes // rows), dtype=np.uint8)
        check = np.empty((count, width), dtype=np.float32) if inspect else None
        rc = fn(
            self.codes.ctypes.data,
            self.scales.ctypes.data,
            None if self.gains is None else self.gains.ctypes.data,
            self.diag.ctypes.data,
            self.bits,
            width,
            rows,
            first,
            count,
            int(t.rope),
            int(t.fmt),
            dst.ctypes.data,
            dst.nbytes,
            stats.ctypes.data,
            None if check is None else check.ctypes.data,
        )
        if rc:
            raise ValueError(f"Invalid compressed weights in {t.dst}, code {rc}")
        return dst, check


def encode(stream, t, weights, aux, fn):
    stats = np.zeros(3, dtype=np.float64)
    digest = hashlib.sha256()
    start = stream.tell()
    if t.fmt == Q.F32:
        vector = norm(t, weights, aux)
        if not np.isfinite(vector).all():
            raise ValueError("Invalid norm weights")
        digest.update(vector)
        stream.write(vector)
    else:
        matrix = Projection(t, weights, aux)
        for first in range(0, t.shape[0], 256):
            data, _ = matrix.pack(fn, first, min(256, t.shape[0] - first), stats)
            digest.update(data)
            stream.write(data)
    if stream.tell() != start + t.nbytes or stream.tell() % 32:
        raise ValueError(f"Unexpected size in {t.dst}")
    return dict(
        name=t.dst,
        sha256=digest.hexdigest(),
        bytes=t.nbytes,
        type=t.fmt.name,
        norm2=float(stats[0]),
        squared_error=float(stats[1]),
        max_abs=float(stats[2]),
    )


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def verify_rows(path, offset, rows, plan):
    if len(rows) > len(plan):
        raise ValueError("Extra tensors")
    with path.open("rb") as f:
        f.seek(offset)
        for entry, t in zip(rows, plan[: len(rows)], strict=True):
            if (entry["name"], entry["type"], entry["bytes"]) != (
                t.dst,
                t.fmt.name,
                t.nbytes,
            ):
                raise ValueError("Tensor layout changed")
            h = hashlib.sha256()
            remain = t.nbytes
            while remain:
                data = f.read(min(remain, 2**20))
                if not data:
                    raise ValueError("Incomplete checkpoint")
                h.update(data)
                remain -= len(data)
            if h.hexdigest() != entry["sha256"]:
                raise ValueError("Checkpoint mismatch")
        return f.tell()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download missing pinned inputs from LoyalAI",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Discard newly downloaded shards after verification",
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        help="Reuse a separate packed checkpoint without downloading, copying or changing it.",
    )
    args = parser.parse_args()
    directory = source_directory(parser, args)
    if sys.byteorder != "little":
        raise RuntimeError("Only little-endian hosts are supported")
    os.umask(0o077)
    print(CREDIT, flush=True)
    WORK.mkdir(exist_ok=True, parents=True)
    lock = (WORK / "puli.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    hashes = inputs(args.download, directory)
    result = WORK / NAME
    if result.exists():
        raise FileExistsError(result)
    head = WORK / "model.header"
    header(head, directory or WORK)
    offset = head.stat().st_size
    plan = list(tensors())
    total = sum(t.nbytes for t in plan) + offset
    source = Path(__file__)
    run = dict(
        revision=REV,
        source_manifest=sha((directory or WORK) / "SHA256SUMS"),
        header=sha(head),
        library=sha(WORK / "pack.so"),
        implementation=sha(source),
        layout=sha(source.with_name("model.py")),
        credit=CREDIT,
    )
    path, checkpoint = result.with_suffix(".part"), WORK / "conversion.json"
    if checkpoint.exists():
        saved = json.loads(checkpoint.read_bytes())
        if saved["run"] != run:
            raise ValueError("The conversion recipe changed")
        rows = saved["tensors"]
        with path.open("rb") as f:
            if f.read(offset) != head.read_bytes():
                raise ValueError("Header mismatch")
        start = verify_rows(path, offset, rows, plan)
    else:
        rows, start = [], offset
        with path.open("xb") as f:
            f.write(head.read_bytes())
        save(checkpoint, dict(run=run, tensors=[]))
    fn = kernel()
    scales = fetch("scales.st", hashes["scales.st"], args.download, directory)
    with path.open("r+b") as f, safe_open(scales, framework="np") as aux:
        f.seek(start)
        f.truncate()
        start_time = time.monotonic()
        for filename, group in groupby(plan[len(rows) :], key=lambda t: t.file):
            if shutil.disk_usage(WORK).free < 4 * 2**30:
                raise OSError("Low on disk space")
            created = not (WORK / filename).exists()
            shard = fetch(filename, hashes[filename], args.download, directory)
            with safe_open(shard, framework="np") as weights:
                for t in group:
                    rows.append(encode(f, t, weights, aux, fn))
            f.flush()
            os.fsync(f.fileno())
            save(checkpoint, dict(run=run, tensors=rows))
            if args.stream and args.download and directory is None and created:
                shard.unlink()
            print(
                filename,
                len(rows),
                f.tell(),
                round(time.monotonic() - start_time, 1),
                "seconds",
                flush=True,
            )
    if (
        path.stat().st_size != total
        or len(rows) != len(plan)
        or verify_rows(path, offset, rows, plan) != total
    ):
        raise ValueError("Incomplete model")
    signature = sha(path)
    path.replace(result)
    save(
        WORK / "verification.json",
        dict(run=run, tensors=rows, sha256=signature, bytes=total),
    )
    print(signature, result.name, flush=True)


if __name__ == "__main__":
    main()
