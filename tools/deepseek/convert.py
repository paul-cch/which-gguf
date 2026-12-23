"""Convert the pinned Unsloth MXFP8 Engram table to stock PTQ1_0 in one pass."""

from __future__ import annotations

import argparse
import array
import bisect
import contextlib
import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

import requests

REVISION = "d84dcdef7b153330554f89c54070152486b12b8f"
REPO = "unsloth/DeepSeek-V4.1-Flash-1214-GGUF"
PREFIX = "DeepSeek-V4.1-Flash-1214-engram-"
REMOTE = (
    f"https://huggingface.co/{REPO}/resolve/{REVISION}/engram/{PREFIX}MXFP8.gguf_file"
)
INPUT_SHA = "74c016d8a6e0a60c42691bf811750b8de39001e46262bd93334d692270ebbb80"
HEADER_SHA = "d0a46949280f65dbe7b0e3bf7d8969a8f3127cfe8c185808d55d739a59ab1c66"
LOOKUP_SHA = "2284a30d4929f227c568da77b439e83def8e7dfd81d74a1cbbee6e9b722fa6e6"
TARGET = "DeepSeek-V4.1-Flash-1214-Engram-PTQ1_0.gguf_file"
ROWS = 768022850
HEADER = 192
STEP = 131072
SOURCE = 264
OUTPUT = 56
LENGTH = HEADER + ROWS * SOURCE
FINAL = HEADER + ROWS * OUTPUT


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def header(buf):
    require(hashlib.sha256(buf).hexdigest() == HEADER_SHA, "Unexpected source header")
    require(struct.unpack_from("<I", buf, 161) == (43,), "Bad MXFP8 type")
    # Keep the publisher's stand-alone shard metadata. Change the tensor type only.
    return buf[:161] + struct.pack("<I", 143) + buf[165:]


def blocks(local):
    """Continue failed HTTP transfers only at the last complete chunk boundary."""
    if local is not None:
        require(local.is_file() and local.stat().st_size == LENGTH, "Wrong input size")
        with local.open("rb") as f:
            yield f.read(HEADER)
            while buf := f.read(STEP * SOURCE):
                yield buf
        return
    offset = 0
    failures = 0
    with requests.Session() as session:
        session.headers.update(
            {"Accept-Encoding": "identity", "User-Agent": "which-gguf-engram/1.0"}
        )
        while offset < LENGTH:
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            try:
                with session.get(
                    REMOTE, headers=headers, stream=True, timeout=(25, 150)
                ) as r:
                    if r.status_code in (408, 429, 500, 502, 503, 504):
                        raise requests.ConnectionError("Temporary HTTP failure")
                    if offset:
                        require(
                            r.status_code == 206
                            and r.headers.get("Content-Range")
                            == f"bytes {offset}-{LENGTH - 1}/{LENGTH}",
                            "Incorrect resume range",
                        )
                    else:
                        require(r.status_code == 200, f"HTTP status {r.status_code}")
                    require(
                        int(r.headers.get("Content-Length", LENGTH - offset))
                        == LENGTH - offset,
                        "Incorrect transfer length",
                    )
                    buf = bytearray()
                    for piece in r.iter_content(2**20):
                        buf.extend(piece)
                        while offset < LENGTH:
                            size = (
                                HEADER
                                if offset == 0
                                else min(STEP * SOURCE, LENGTH - offset)
                            )
                            if len(buf) < size:
                                break
                            part = bytes(memoryview(buf)[:size])
                            del buf[:size]
                            offset += size
                            failures = 0
                            yield part
                            del part
                    require(not buf, "Extra data after the table")
                    if offset < LENGTH:
                        raise requests.ConnectionError("Interrupted transfer")
            except requests.RequestException:
                failures += 1
                if failures > 5:
                    raise OSError("Could not resume input transfer") from None
                print("Resuming input at byte", offset, flush=True)
                time.sleep(10 * failures)


def convert(block, program):
    require(0 < len(block) <= STEP * SOURCE and len(block) % SOURCE == 0, "Partial row")
    n = len(block) // SOURCE
    result = subprocess.run(
        [program], input=block, capture_output=True, timeout=360, check=False
    )
    if result.returncode:
        raise ValueError(f"Encoding failed with exit status {result.returncode}")
    stats = json.loads(result.stderr)
    require(
        stats["rows"] == n and len(result.stdout) == n * OUTPUT, "Wrong output size"
    )
    require(
        0 <= stats["empty_blocks"] <= n * 2 and 0 <= stats["nonzero"] <= n * 256,
        "Unexpected block counts",
    )
    require(
        0 <= stats["error"] <= stats["squares"] < math.inf
        and 0 <= stats["decoded"] < math.inf,
        "Unexpected encoding statistics",
    )
    return result.stdout, stats


def sample_indices(filename):
    if filename is None:
        return []
    raw = filename.read_bytes()
    require(
        sys.byteorder == "little" and hashlib.sha256(raw).hexdigest() == LOOKUP_SHA,
        "Use the pinned WikiText-2 lookup positions",
    )
    ids = sorted(set(array.array("I", raw)))
    require(
        0 <= ids[0] and ids[-1] < ROWS and len(ids) == 316912,
        "Invalid lookup positions",
    )
    return ids


def run(program, dest, local, positions):
    require(
        sys.byteorder == "little" and program.is_file(),
        "Need the little-endian encoder",
    )
    ids = sample_indices(positions)
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / TARGET
    temp = dest / (TARGET + ".partial")
    log = dest / "progress.jsonl"
    record = dest / "conversion.json"
    selected = dest / "sample.bin"
    for p in (target, temp, log, record, selected):
        require(
            not p.exists() and not p.is_symlink(), "Choose a fresh output directory"
        )
    room = len(ids) * (SOURCE + OUTPUT + 4) + 3 * 2**30
    require(shutil.disk_usage(dest).free > FINAL + room, "Insufficient free space")
    start = time.monotonic()
    binary_hash = digest(program)
    src_hash = hashlib.sha256()
    out_hash = hashlib.sha256()
    stream = blocks(local)
    original = next(stream)
    src_hash.update(original)
    packed = header(original)
    out_hash.update(packed)
    seen = 0
    picked = 0
    totals = {k: 0 for k in ("empty_blocks", "nonzero", "squares", "error", "decoded")}
    with contextlib.ExitStack() as stack:
        f = stack.enter_context(temp.open("xb"))
        journal = stack.enter_context(log.open("x", encoding="utf-8"))
        sample = stack.enter_context(selected.open("xb")) if ids else None
        f.write(packed)
        for i, data in enumerate(stream):
            n = len(data) // SOURCE
            require(n == min(STEP, ROWS - seen), "Incorrect chunk length")
            require(
                shutil.disk_usage(dest).free > (ROWS - seen) * OUTPUT + room,
                "Insufficient free space during encoding",
            )
            src_hash.update(data)
            result, stats = convert(data, program)
            out_hash.update(result)
            for k in totals:
                totals[k] += stats[k]
            if sample:
                stop = bisect.bisect_left(ids, seen + n, picked)
                for pos in ids[picked:stop]:
                    j = pos - seen
                    sample.write(struct.pack("<I", pos))
                    sample.write(data[j * SOURCE : (j + 1) * SOURCE])
                    sample.write(result[j * OUTPUT : (j + 1) * OUTPUT])
                picked = stop
            f.write(result)
            seen += n
            require(f.tell() == HEADER + seen * OUTPUT, "Write error")
            if i % 32 == 0 or seen == ROWS:
                f.flush()
                os.fsync(f.fileno())
                elapsed = round(time.monotonic() - start, 2)
                journal.write(
                    json.dumps(
                        dict(
                            rows=seen,
                            samples=picked,
                            seconds=elapsed,
                            input=src_hash.hexdigest(),
                            output=out_hash.hexdigest(),
                            **totals,
                        )
                    )
                    + "\n"
                )
                journal.flush()
                print(
                    seen,
                    "of",
                    ROWS,
                    "rows",
                    picked,
                    "sampled",
                    elapsed,
                    "s",
                    flush=True,
                )
            del data, result
    require(
        seen == ROWS and picked == len(ids) and temp.stat().st_size == FINAL,
        "Incomplete table",
    )
    require(src_hash.hexdigest() == INPUT_SHA, "Input SHA-256 mismatch")
    require(binary_hash == digest(program), "Encoder changed")
    require(out_hash.hexdigest() == digest(temp), "Readback SHA-256 mismatch")
    info = {
        "repo": REPO,
        "revision": REVISION,
        "input_sha256": INPUT_SHA,
        "input_bytes": LENGTH,
        "rows": ROWS,
        "elements": ROWS * 256,
        "output_sha256": out_hash.hexdigest(),
        "output_bytes": FINAL,
        "relative_rmse": math.sqrt(totals["error"] / totals["squares"]),
        "totals": totals,
        "encoder_sha256": binary_hash,
        "source_sha256": digest(Path(__file__)),
    }
    if sample:
        require(
            selected.stat().st_size == len(ids) * (SOURCE + OUTPUT + 4),
            "Sample size mismatch",
        )
        info.update(
            positions_sha256=LOOKUP_SHA,
            sampled_rows=picked,
            sample_sha256=digest(selected),
        )
    # Do not publish a name until a complete second read has succeeded.
    os.link(temp, target)
    temp.unlink()
    with record.open("x", encoding="utf-8") as f:
        json.dump(info, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(info, sort_keys=True))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("encoder", type=Path)
    cli.add_argument("dest", type=Path)
    src = cli.add_mutually_exclusive_group(required=True)
    src.add_argument("--local", type=Path, help="Existing original MXFP8 .gguf_file")
    src.add_argument(
        "--download",
        action="store_true",
        help="Stream 202.76 GB from the pinned revision",
    )
    cli.add_argument("--positions", type=Path, help="Save the paired evaluation rows")
    args = cli.parse_args()
    os.umask(0o077)
    run(args.encoder.resolve(), args.dest, args.local, args.positions)
