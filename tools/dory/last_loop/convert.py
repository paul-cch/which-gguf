"""Write a four-loop Dory 2.0 GGUF without keeping an extra 8.24 GB copy of the input."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import requests
import urllib3
from common import (
    BASE_BYTES,
    BASE_HEAD,
    BYTES,
    FILE,
    ROWS,
    SOURCE,
    TOTAL,
    Q,
    digest,
    encode,
    importance,
    library,
    matrix_list,
    prepare,
    require,
    sha,
    source,
)


class HubStream:
    """Sequential reads. A disconnect reopens at the first unread byte of the same revision."""

    def __init__(self):
        info = source()
        self.url = f"https://huggingface.co/{info['repo']}/resolve/{info['revision']}/{info['path']}"
        self.response = None
        self.offset = 0
        self.reopens = 0

    def close(self):
        if self.response is not None:
            self.response.close()
            self.response = None

    def connect(self):
        headers = {"Accept-Encoding": "identity"}
        if self.offset:
            headers["Range"] = f"bytes={self.offset}-{BASE_BYTES - 1}"
        self.response = requests.get(
            self.url, headers=headers, stream=True, timeout=(20, 150)
        )
        r = self.response
        r.raise_for_status()
        require(r.url.startswith("https://"), "HTTPS required")
        if self.offset:
            require(
                r.status_code == 206
                and r.headers.get("Content-Range")
                == f"bytes {self.offset}-{BASE_BYTES - 1}/{BASE_BYTES}",
                "Unexpected resume range",
            )
        else:
            require(r.status_code == 200, "Unexpected Hub response")
        if "Content-Length" in r.headers:
            require(
                int(r.headers["Content-Length"]) == BASE_BYTES - self.offset,
                "Unexpected length",
            )

    def read(self, n):
        require(0 < n <= BASE_BYTES - self.offset, "Read outside source")
        chunks = []
        while n:
            try:
                if self.response is None:
                    self.connect()
                part = self.response.raw.read(n)
                if not part:
                    raise EOFError()
            except (
                requests.RequestException,
                urllib3.exceptions.HTTPError,
                EOFError,
                OSError,
            ):
                self.close()
                if self.reopens >= 4:
                    raise OSError(
                        f"Hub stream interrupted at byte {self.offset}"
                    ) from None
                self.reopens += 1
                print("Reopening input at", self.offset, flush=True)
                time.sleep(2**self.reopens)
                continue
            self.offset += len(part)
            chunks.append(part)
            n -= len(part)
        return b"".join(chunks)


def fetch_matrices(folder):
    folder.mkdir(exist_ok=True, parents=True)
    for m in matrix_list():
        f = folder / m["path"]
        if not f.exists():
            url = f"https://huggingface.co/{m['repo']}/resolve/{m['revision']}/{m['path']}"
            try:
                with requests.get(
                    url,
                    headers={"Accept-Encoding": "identity"},
                    stream=True,
                    timeout=(20, 80),
                ) as response:
                    response.raise_for_status()
                    payload = response.raw.read(m["bytes"] + 1)
            except (requests.RequestException, urllib3.exceptions.HTTPError):
                raise OSError("Matrix transfer interrupted") from None
            require(
                len(payload) == m["bytes"] and sha(payload) == m["sha256"],
                "Invalid importance matrix",
            )
            with f.open("xb") as out:
                out.write(payload)
        require(
            not f.is_symlink() and digest(f) == m["sha256"], "Invalid matrix on disk"
        )


def row_stats(stats, peak):
    return {
        "squared_norm": float(stats[0]),
        "squared_error": float(stats[1]),
        "audit_squared_norm": float(stats[2]),
        "audit_squared_error": float(stats[3]),
        "max_abs_error": float(peak),
    }


def checkpoint(args, path, journal):
    """Only reuse a complete tensor boundary with a caller-verified journal."""
    if not args.resume_journal:
        require(not path.exists() and not journal.exists(), "Use a fresh destination")
        return []
    require(args.ggml is not None, "Supply --ggml to check saved rows")
    require(
        path.is_file()
        and journal.is_file()
        and path.stat().st_nlink == journal.stat().st_nlink == 1
        and path.stat().st_size == BYTES
        and digest(journal) == args.resume_journal,
        "Check the partial model and journal",
    )
    raw = journal.read_bytes()
    require(raw.endswith(b"\n"), "Unfinished journal line")
    records = [json.loads(line) for line in raw.splitlines()]
    require(0 < len(records) <= 774, "Wrong tensor count")
    end = records[-1]["offset"] + records[-1]["bytes"]
    require(0 < end <= BYTES, "Checkpoint outside output")
    # Never overwrite an unjournaled partial tensor.
    with path.open("rb") as f:
        f.seek(end)
        for data in iter(lambda: f.read(2**20), b""):
            require(not data.strip(b"\0"), "Unjournaled bytes after checkpoint")
    return records


def verify_saved(record, data, a, b, read, out, out_hash, runtime):
    from audit import verify_rows

    require(
        {k: record[k] for k in data} == {**data, "shape": list(a.shape)},
        "Wrong tensor metadata",
    )
    src = hashlib.sha256()
    dst = hashlib.sha256()
    height = math.prod(b.shape[1:])
    stride = b.size // height
    require(b.size == stride * height and a.size % height == 0, "Invalid tensor stride")
    largest = 0.0
    for pos in range(0, height, ROWS):
        n = min(height - pos, ROWS)
        raw = read(n * (a.size // height))
        saved = out.read(stride * n)
        require(len(saved) == stride * n, "Short checkpoint")
        src.update(raw)
        dst.update(saved)
        out_hash.update(saved)
        if a.kind == Q.F32:
            require(saved == raw, "Modified F32 tensor")
        else:
            _, err = verify_rows(runtime, saved[:stride], b.kind, b.shape[0])
            largest = max(largest, err)
    require(
        src.hexdigest() == record["input_sha256"]
        and dst.hexdigest() == record["sha256"],
        "Source or checkpoint mismatch for " + a.name,
    )
    return largest


def convert(args, stream):
    lib = library(args.library)
    folder = args.out
    path = folder / (FILE + ".partial")
    final = folder / FILE
    report = folder / "conversion.json"
    journal = folder / "tensors.jsonl"
    require(
        not any(p.is_symlink() for p in (path, final, journal, report))
        and not final.exists()
        and not report.exists(),
        "Use a fresh destination",
    )
    records = checkpoint(args, path, journal)
    if records:
        from audit import runtime

        check_lib = runtime(args.ggml)
    require(
        shutil.disk_usage(folder).free > (0 if records else BYTES) + args.keep_free,
        "Not enough free disk",
    )
    src_hash = hashlib.sha256()
    out_hash = hashlib.sha256()

    def read(n):
        block = stream.read(n)
        require(len(block) == n, "Short read")
        src_hash.update(block)
        return block

    head, before, after = prepare(read(BASE_HEAD), args.header, folder)
    train, audit = importance(args.matrices, before)
    total = 0
    start = time.monotonic()
    largest = 0.0
    arrays = 0
    summary = np.zeros(4, dtype=np.float64)
    peak = 0.0
    native_samples = 0
    with (
        path.open("r+b" if records else "xb") as out,
        journal.open("a" if records else "x") as log,
    ):
        if records:
            require(out.read(len(head)) == head, "Checkpoint header mismatch")
        else:
            os.posix_fallocate(out.fileno(), 0, BYTES)
            out.write(head)
        out_hash.update(head)
        for i, (a, b) in enumerate(zip(before, after, strict=True)):
            require(out.tell() == b.offset, "Wrong output position")
            per_source = hashlib.sha256()
            per_output = hashlib.sha256()
            count = math.prod(a.shape)
            total += count
            data = {
                "index": i,
                "name": a.name,
                "shape": a.shape,
                "type": b.kind.name,
                "input_bytes": a.size,
                "bytes": b.size,
                "count": count,
                "offset": b.offset,
            }
            if i < len(records):
                record = records[i]
                largest = max(
                    largest,
                    verify_saved(record, data, a, b, read, out, out_hash, check_lib),
                )
                require(out.tell() == b.offset + b.size, "Wrong checkpoint position")
                if a.kind != Q.F32:
                    keys = (
                        "squared_norm",
                        "squared_error",
                        "audit_squared_norm",
                        "audit_squared_error",
                    )
                    values = np.array([record[k] for k in keys], dtype=np.float64)
                    require(
                        np.isfinite(values).all()
                        and (values >= 0).all()
                        and math.isfinite(record["max_abs_error"])
                        and record["max_abs_error"] >= 0
                        and record["decoder_rows"] == math.ceil(a.shape[1] / ROWS)
                        and record["encoder_importance"]
                        == (a.name in train and b.kind != Q.Q8_0)
                        and record["audit_importance"] == (a.name in audit),
                        "Invalid saved error record",
                    )
                    summary += values
                    peak = max(peak, record["max_abs_error"])
                    arrays += 1
                    native_samples += record["decoder_rows"]
                if (i + 1) % 100 == 0 or i + 1 == len(records):
                    print(
                        "Verified",
                        i + 1,
                        "saved tensors through byte",
                        out.tell(),
                        flush=True,
                    )
                if i + 1 == len(records):
                    require(
                        digest(journal) == args.resume_journal
                        and shutil.disk_usage(folder).free > args.keep_free,
                        "Journal changed or insufficient free space",
                    )
                    out.seek(out.tell())
                continue
            if a.kind == Q.F32:
                block = read(a.size)
                require(
                    np.isfinite(np.frombuffer(block, dtype="<f4")).all(), "Invalid F32"
                )
                out.write(block)
                per_source.update(block)
                per_output.update(block)
                out_hash.update(block)
            else:
                width, n = a.shape
                sums = np.zeros(4, dtype=np.float64)
                maximum = 0.0
                samples = 0
                for pos in range(0, n, ROWS):
                    num = min(n - pos, ROWS)
                    raw = read(2 * width * num)
                    payload, stats, err = encode(
                        lib,
                        raw,
                        b.kind,
                        num,
                        width,
                        train.get(a.name),
                        audit.get(a.name),
                    )
                    largest = max(largest, err)
                    samples += 1
                    per_source.update(raw)
                    per_output.update(payload)
                    out_hash.update(payload)
                    out.write(payload)
                    sums += stats[:4]
                    maximum = max(maximum, stats[4])
                arrays += 1
                native_samples += samples
                summary += sums
                peak = max(peak, maximum)
                data.update(row_stats(sums, maximum))
                data.update(
                    encoder_importance=a.name in train and b.kind != Q.Q8_0,
                    audit_importance=a.name in audit,
                    decoder_rows=samples,
                )
            require(out.tell() == b.offset + b.size, "Short tensor")
            data.update(
                input_sha256=per_source.hexdigest(), sha256=per_output.hexdigest()
            )
            print(
                json.dumps(data, sort_keys=True, allow_nan=False), file=log, flush=True
            )
            if i % 20 == 0 or i == len(before) - 1:
                out.flush()
                require(shutil.disk_usage(folder).free > args.keep_free, "Disk guard")
                print(
                    i + 1,
                    "of",
                    len(before),
                    "tensors,",
                    total,
                    "weights,",
                    out.tell(),
                    "bytes,",
                    round(time.monotonic() - start, 1),
                    "s",
                    flush=True,
                )
        require(
            total == TOTAL
            and arrays == 468
            and out.tell() == BYTES
            and src_hash.hexdigest() == SOURCE,
            "Incomplete file or original checksum mismatch",
        )
        out.flush()
        os.fsync(out.fileno())
        os.fsync(log.fileno())
    require(
        path.stat().st_size == BYTES and digest(path) == out_hash.hexdigest(),
        "Output readback mismatch",
    )
    info = {
        "schema": 1,
        "file": FILE,
        "bytes": BYTES,
        "source_sha256": SOURCE,
        "sha256": out_hash.hexdigest(),
        "tensors": len(before),
        "quantized_tensors": arrays,
        "parameters": total,
        "decoder_rows": native_samples,
        "decoder_max_abs_diff": largest,
        "tensor_records_sha256": digest(journal),
        "summary": row_stats(summary, peak),
    }
    with report.open("x") as f:
        json.dump(info, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.link(path, final)
    path.unlink()
    print(FILE, info["sha256"], BYTES, "bytes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--bf16", type=Path, help="The pinned original NVIDIA GGUF"
    )
    source_group.add_argument(
        "--stream",
        action="store_true",
        help="Read the pinned original directly from the Hub",
    )
    parser.add_argument("--fetch-matrices", action="store_true")
    parser.add_argument(
        "--resume-journal",
        metavar="SHA256",
        help="After a clean stop at a tensor boundary, verify and keep this journaled prefix",
    )
    parser.add_argument(
        "--ggml", type=Path, help="Pinned libggml-base.so for recovery checks"
    )
    parser.add_argument(
        "--keep-free", type=int, default=1024**3, help="Minimum free disk in bytes"
    )
    for key in ("header", "library", "matrices", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    require(args.keep_free >= 0, "Negative disk reserve")
    os.umask(0o077)
    args.out.mkdir(exist_ok=True)
    require(args.out.is_dir() and not args.out.is_symlink(), "Use a local directory")
    with (args.out / "conversion.lock").open("ab") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.fetch_matrices:
            fetch_matrices(args.matrices)
        if args.bf16:
            require(args.bf16.stat().st_size == BASE_BYTES, "Unexpected source size")
        stream = HubStream() if args.stream else args.bf16.open("rb")
        with contextlib.closing(stream):
            convert(args, stream)


if __name__ == "__main__":
    main()
