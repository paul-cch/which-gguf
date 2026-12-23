"""Read the pinned 110.6 GB IQ4_NL table once. Keep only the real text's encoded rows."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import requests
from convert import HEADER, LOOKUP_SHA, REPO, REVISION, ROWS, digest, require

WIDTH = 144
SIZE = HEADER + ROWS * WIDTH
NAME = "engram/DeepSeek-V4.1-Flash-1214-engram-IQ4_NL.gguf_file"
URL = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{NAME}"
SHA = "256e73f36ac06c9c8b72888e13665dada6b0fa4e563d5f63a2740a8e9eb724c2"
HEAD = "6d9f3f054fe9c4f61c2c2e343c9f874c3f055519fa611726d300e86659ea01d7"
CHUNK = 32768 * WIDTH


def network():
    # Keep a rolling full-file digest. A disconnect resumes at the first unread byte.
    offset, attempts = 0, 0
    with requests.Session() as s:
        s.headers.update(
            {"Accept-Encoding": "identity", "User-Agent": "which-gguf-engram/1.1"}
        )
        while offset < SIZE:
            try:
                headers = {"Range": f"bytes={offset}-"} if offset else {}
                with s.get(URL, headers=headers, stream=True, timeout=(25, 180)) as r:
                    if r.status_code in (408, 429, 500, 502, 503, 504):
                        raise requests.ConnectionError("Temporarily unavailable")
                    require(r.url.startswith("https://"), "HTTPS required")
                    if offset:
                        require(
                            r.status_code == 206
                            and r.headers.get("Content-Range")
                            == f"bytes {offset}-{SIZE - 1}/{SIZE}",
                            "Incorrect restart range",
                        )
                    else:
                        require(r.status_code == 200, f"HTTP status {r.status_code}")
                    require(
                        int(r.headers.get("Content-Length", SIZE - offset))
                        == SIZE - offset,
                        "Wrong length",
                    )
                    for part in r.iter_content(CHUNK):
                        require(0 < len(part) <= SIZE - offset, "Unexpected transfer")
                        offset += len(part)
                        yield part
                    if offset != SIZE:
                        raise requests.ConnectionError("Short response")
            except requests.RequestException:
                if attempts >= 5:
                    raise OSError(f"Transfer interrupted at {offset}") from None
                attempts += 1
                print("Continuing at byte", offset, flush=True)
                time.sleep(2**attempts)


def local(path):
    require(path.is_file() and path.stat().st_size == SIZE, "Wrong input size")
    with path.open("rb") as f:
        while piece := f.read(CHUNK):
            yield piece


def extract(parts, ids, out, *, rows=ROWS, header_sha=HEAD, source_sha=SHA):
    require(
        ids.ndim == 1
        and 0 < len(ids) <= rows
        and 0 <= ids[0]
        and ids[-1] < rows
        and np.all(ids[1:] > ids[:-1]),
        "Expected sorted distinct row IDs",
    )
    sha = hashlib.sha256()
    buf = bytearray()
    have_header = False
    start, seen, mark = 0, 0, 2**32
    for part in parts:
        sha.update(part)
        buf.extend(part)
        if not have_header:
            if len(buf) < HEADER:
                continue
            require(
                hashlib.sha256(buf[:HEADER]).hexdigest() == header_sha,
                "Incorrect header",
            )
            out.write(buf[:HEADER])
            del buf[:HEADER]
            have_header = True
        n = len(buf) // WIDTH
        if not n:
            continue
        stop = start + n
        require(stop <= rows, "Oversized table")
        limit = int(ids.searchsorted(stop))
        if limit > seen:
            selected = np.frombuffer(buf, dtype=np.uint8, count=n * WIDTH).reshape(
                n, WIDTH
            )[ids[seen:limit] - start]
            out.write(selected.tobytes())
        del buf[: n * WIDTH]
        start, seen = stop, limit
        if start * WIDTH >= mark:
            print(start, "of", rows, "rows read,", seen, "saved", flush=True)
            mark += 2**32
    require(
        have_header and start == rows and not buf and seen == len(ids),
        "Incomplete rows",
    )
    require(sha.hexdigest() == source_sha, "Table checksum mismatch")


def collect(path, positions, dest):
    require(digest(positions) == LOOKUP_SHA, "Use the pinned WikiText-2 row IDs")
    ids = np.unique(np.fromfile(positions, dtype="<u4"))
    require(len(ids) == 316912, "Unexpected row count")
    dest.mkdir()
    require(
        shutil.disk_usage(dest).free > len(ids) * WIDTH + 2**30,
        "Insufficient disk space",
    )
    partial = dest / "iq.sample.partial"
    result = dest / "iq.sample"
    with partial.open("xb") as f:
        extract(local(path) if path else network(), ids, f)
        f.flush()
        os.fsync(f.fileno())
    require(partial.stat().st_size == HEADER + len(ids) * WIDTH, "Sample size mismatch")
    info = {
        "input_sha256": SHA,
        "bytes_read": SIZE,
        "rows": len(ids),
        "positions_sha256": LOOKUP_SHA,
        "sample_sha256": digest(partial),
    }
    os.link(partial, result)
    partial.unlink()
    with (dest / "iq.json").open("x") as f:
        json.dump(info, f, sort_keys=True, indent=2)
        f.write("\n")
    print(info)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("positions", type=Path)
    cli.add_argument("dest", type=Path)
    src = cli.add_mutually_exclusive_group(required=True)
    src.add_argument("--local", type=Path)
    src.add_argument("--download", action="store_true")
    args = cli.parse_args()
    os.umask(0o077)
    collect(args.local, args.positions, args.dest)
