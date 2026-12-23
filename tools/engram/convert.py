"""Stream the pinned Qwen4 BF16 n-gram table into two compact llama.cpp PLE files."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(os.environ.get("WORKDIR", ROOT / ".work")).resolve() / "ngram"
REV = "3260a77d6f04ad2a5b227b1915b6a1d148140fad"
REPO = "unsloth/Qwen4-35B-A3B-GGUF"
SOURCE = f"https://huggingface.co/{REPO}/resolve/{REV}/engram/Qwen4-35B-A3B-engram-BF16.gguf_file"
SHA = "a58ad32bc6398722fb79ea3a67f3cce6ac43888cec3842aefd0e10d52016a68f"
HEADER_SHA = "ee6bfdfc66ab069cab7fe94b0ecf88dd4dfb3160652da973aca0acc831db967a"
ROWS = 160003584
HEADER = 192
ROW_BYTES = 256
SIZE = HEADER + ROWS * ROW_BYTES
CHUNK = 131072
FORMATS = {"Q2_0": (42, 36), "PTQ1_0": (143, 28)}
SAMPLE_STRIDE = 4096


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def hash_bytes(blob):
    return hashlib.sha256(blob).hexdigest()


def output(name):
    return HERE / f"Qwen4-35B-A3B-Engram-{name}.gguf"


def header(source, type_id):
    # The input has one tensor in a 192-byte header. Keep the PLE-only shard
    # geometry and split metadata exactly. Change only its tensor encoding.
    if len(source) != HEADER or hash_bytes(source) != HEADER_SHA:
        raise ValueError("Unexpected input header")
    if struct.unpack_from("<I", source, 161) != (30,):
        raise ValueError("Expected BF16")
    return source[:161] + struct.pack("<I", type_id) + source[165:]


def chunks(local):
    """Continue an interrupted transfer at the last complete chunk boundary."""
    offset = 0
    failures = 0
    while offset < SIZE:
        if local:
            if local.stat().st_size != SIZE:
                raise ValueError("Wrong length for BF16 source")
            with local.open("rb") as stream:
                yield stream.read(HEADER)
                while block := stream.read(CHUNK * ROW_BYTES):
                    yield block
            return
        headers = {"Accept-Encoding": "identity", "User-Agent": "which-gguf/engram"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            with requests.get(
                SOURCE, headers=headers, stream=True, timeout=(20, 150)
            ) as response:
                if offset:
                    if (
                        response.status_code != 206
                        or response.headers.get("Content-Range")
                        != f"bytes {offset}-{SIZE - 1}/{SIZE}"
                    ):
                        raise ValueError("Wrong continuation range")
                elif response.status_code != 200:
                    raise ValueError(
                        f"Unexpected download status {response.status_code}"
                    )
                if (
                    int(response.headers.get("Content-Length", SIZE - offset))
                    != SIZE - offset
                ):
                    raise ValueError("Wrong source length")
                buf = bytearray()
                for piece in response.iter_content(2**20):
                    buf.extend(piece)
                    while offset < SIZE:
                        need = (
                            HEADER
                            if offset == 0
                            else min(CHUNK * ROW_BYTES, SIZE - offset)
                        )
                        if len(buf) < need:
                            break
                        data = bytes(buf[:need])
                        del buf[:need]
                        offset += need
                        yield data
                if buf:
                    raise ValueError("Trailing bytes in source")
                if offset != SIZE:
                    raise requests.ConnectionError("Interrupted source")
        except requests.RequestException:
            failures += 1
            if failures >= 5:
                raise OSError("Could not complete the source transfer") from None
            time.sleep(5 * failures)


def encode(block, binary):
    n = len(block) // ROW_BYTES
    if not n or len(block) != n * ROW_BYTES:
        raise ValueError("Partial input row")
    p = subprocess.run(
        [binary], input=block, capture_output=True, check=True, timeout=300
    )
    reported, flipped, squares, q2, ternary = p.stderr.decode().split()
    if int(reported) != n or len(p.stdout) != n * 64:
        raise ValueError("Missing output rows")
    values = np.frombuffer(p.stdout, np.uint8).reshape(n, 64)
    stats = {
        "rows": n,
        "negative_scales": int(flipped),
        "squares": float(squares),
        "Q2_0_error": float(q2),
        "PTQ1_0_error": float(ternary),
    }
    if not all(math.isfinite(x) and x >= 0 for x in stats.values()):
        raise ValueError("Invalid error totals")
    return {"Q2_0": values[:, :36].tobytes(), "PTQ1_0": values[:, 36:].tobytes()}, stats


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")
    tmp.replace(path)


def run(local):
    binary = HERE / "encode"
    signature = [sha(binary), sha(Path(__file__)), SHA]
    work = HERE / "progress"
    work.mkdir(exist_ok=True)
    receipt = HERE / "encoding.json"
    if receipt.is_file():
        data = json.loads(receipt.read_text())
        if data["signature"] != signature or any(
            sha(output(k)) != data["sha256"][k] for k in FORMATS
        ):
            raise ValueError("Previous conversion changed")
        print("Verified existing conversion", data["sha256"])
        return
    paths = {k: output(k).with_suffix(".part") for k in FORMATS}
    for key, path in paths.items():
        if output(key).exists() and not path.exists():
            raise ValueError(
                "Found a completed file without its final receipt. Use a fresh directory."
            )
    if (
        not local
        and shutil.disk_usage(HERE).free
        < sum(
            ROWS * FORMATS[k][1]
            + HEADER
            - (path.stat().st_size if path.is_file() else 0)
            for k, path in paths.items()
        )
        + 2**30
    ):
        raise OSError("Insufficient space for output")
    total = hashlib.sha256()
    start = time.monotonic()
    listing = iter(chunks(local))
    original = next(listing)
    total.update(original)
    for k, (type_id, _) in FORMATS.items():
        expect = header(original, type_id)
        if paths[k].exists():
            with paths[k].open("rb") as f:
                if f.read(HEADER) != expect:
                    raise ValueError("Wrong header in scratch file")
        else:
            paths[k].write_bytes(expect)
    print("Validated BF16 PLE header", flush=True)
    logs = []
    offset = 0
    with (HERE / "sample.bf16").open("wb") as samples:
        for i, block in enumerate(listing):
            total.update(block)
            n = len(block) // ROW_BYTES
            rows = np.frombuffer(block, np.uint8).reshape(n, ROW_BYTES)
            samples.write(rows[::SAMPLE_STRIDE].tobytes())
            record = work / f"{i:04d}.json"
            if record.exists():
                entry = json.loads(record.read_text())
                if (
                    entry["signature"] != signature
                    or entry["source"] != hash_bytes(block)
                    or entry["start"] != offset
                    or entry["metrics"]["rows"] != n
                ):
                    raise ValueError("Different source, converter or sample")
                for name, (_, size) in FORMATS.items():
                    with paths[name].open("rb") as f:
                        f.seek(HEADER + size * offset)
                        if hash_bytes(f.read(size * n)) != entry["outputs"][name]:
                            raise ValueError("Damaged output")
            else:
                if shutil.disk_usage(HERE).free < 2**30:
                    raise OSError("Insufficient scratch space")
                pieces, metrics = encode(block, binary)
                for name, piece in pieces.items():
                    with paths[name].open("r+b") as f:
                        f.seek(HEADER + FORMATS[name][1] * offset)
                        f.write(piece)
                entry = {
                    "source": hash_bytes(block),
                    "signature": signature,
                    "start": offset,
                    "metrics": metrics,
                    "outputs": {k: hash_bytes(p) for k, p in pieces.items()},
                }
                save(record, entry)
            logs.append(entry["metrics"])
            offset += n
            if i % 25 == 0:
                print(
                    offset,
                    "of",
                    ROWS,
                    "rows",
                    round(time.monotonic() - start),
                    "s",
                    flush=True,
                )
    if offset != ROWS or total.hexdigest() != SHA:
        raise ValueError("Source checksum mismatch")
    for k, (_, size) in FORMATS.items():
        if paths[k].stat().st_size != HEADER + ROWS * size:
            raise ValueError("Invalid output length")
    sums = {field: sum(m[field] for m in logs) for field in logs[0]}
    result = {
        "signature": signature,
        "source_sha256": total.hexdigest(),
        "sha256": {k: sha(p) for k, p in paths.items()},
        "bytes": {k: p.stat().st_size for k, p in paths.items()},
        "totals": sums,
        "sample_sha256": sha(HERE / "sample.bf16"),
        "relative_rmse": {
            k: math.sqrt(sums[k + "_error"] / sums["squares"]) for k in FORMATS
        },
    }
    for k, path in paths.items():
        path.replace(output(k))
    save(receipt, result)
    print("Conversion complete", result, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--source", type=Path, help="Local copy of the exact 40.96 GB BF16 table"
    )
    source.add_argument(
        "--download",
        action="store_true",
        help="Stream the source without keeping a full copy",
    )
    os.umask(0o077)
    run(cli.parse_args().source)
