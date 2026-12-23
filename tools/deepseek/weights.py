"""Read the two BF16 Engram projection matrices from one pinned GGUF shard."""

from __future__ import annotations

import argparse
import hashlib
import os
import tempfile
from pathlib import Path

import gguf
import requests
from convert import REPO, REVISION, digest, require

NAME = "Q8_0/DeepSeek-V4.1-Flash-1214-Q8_0-00009-of-00009.gguf"
URL = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{NAME}"
LFS = "7c7febad3bab6b3dd16f4e6d50c9811c76ef2524b04040aa827d47af666faa02"
TOTAL = 16835109952
HEADER = 56384
HEADER_SHA = "c528c9ba00f247ec1432587faa11dd4de7a2eeb454a6f331b736ceae41a418ac"
# Layer 14's F32 gate occupies 81,920 bytes between the BF16 matrices.
OFFSETS = (16205882432, 16520537152)
MATRIX_BYTES = 6144 * 25600 * 2
PAYLOAD_SHA = "09e92afec42fcabf97caa833ca664cfb32a2f5f3073a26e12f11277a92b032fa"


def get(start, stop):
    """Fetch exactly [start, stop). Do not accept a fallback to the entire shard."""
    try:
        with requests.get(
            URL,
            headers={
                "Range": f"bytes={start}-{stop - 1}",
                "Accept-Encoding": "identity",
                "User-Agent": "which-gguf-engram/1.0",
            },
            stream=True,
            timeout=(30, 180),
        ) as response:
            require(
                response.status_code == 206
                and response.headers.get("Content-Range")
                == f"bytes {start}-{stop - 1}/{TOTAL}"
                and response.headers.get("Content-Encoding", "identity") == "identity",
                "Unexpected range result",
            )
            for prev in response.history:
                if "X-Linked-Etag" in prev.headers:
                    require(
                        prev.headers["X-Linked-Etag"].strip('"') == LFS,
                        "Unexpected shard",
                    )
            length = 0
            for block in response.iter_content(2**20):
                length += len(block)
                require(length <= stop - start, "Range longer than requested")
                yield block
            require(length == stop - start, "Incomplete byte range")
    except requests.RequestException:
        raise OSError("Could not retrieve GGUF byte range") from None


def validate_header(buf, folder):
    require(hashlib.sha256(buf).hexdigest() == HEADER_SHA, "Unexpected part 9 metadata")
    # The reader needs a file of the correct length. No tensor data is read here.
    with tempfile.NamedTemporaryFile(dir=folder) as f:
        f.write(buf)
        f.truncate(TOTAL)
        f.flush()
        reader = gguf.GGUFReader(f.name)
        require(
            reader.data_offset == HEADER and len(reader.tensors) == 922,
            "Bad tensor directory",
        )
        for idx, layer in enumerate((1, 14)):
            name = f"blk.{layer}.engram_kv.weight"
            (matrix,) = [t for t in reader.tensors if t.name == name]
            require(
                matrix.tensor_type == gguf.GGMLQuantizationType.BF16
                and tuple(matrix.shape) == (6144, 25600)
                and matrix.data_offset == OFFSETS[idx]
                and matrix.n_bytes == MATRIX_BYTES,
                "Unexpected tensor layout",
            )
        require(OFFSETS[1] + MATRIX_BYTES == TOTAL, "Unexpected tensor extent")


def extract(dest, header=None):
    partial = dest.with_name(dest.name + ".partial")
    require(
        all(not p.exists() and not p.is_symlink() for p in (dest, partial)),
        "Use a fresh filename",
    )
    buf = header.read_bytes() if header else b"".join(get(0, HEADER))
    validate_header(buf, dest.parent)
    sha = hashlib.sha256()
    with partial.open("xb") as f:
        for start in OFFSETS:
            for block in get(start, start + MATRIX_BYTES):
                f.write(block)
                sha.update(block)
        f.flush()
        os.fsync(f.fileno())
    require(
        partial.stat().st_size == 2 * MATRIX_BYTES
        and digest(partial) == sha.hexdigest(),
        "Readback failed",
    )
    require(sha.hexdigest() == PAYLOAD_SHA, "Projection weights changed")
    os.link(partial, dest)
    partial.unlink()
    print("BF16 matrices", 2, "bytes", 2 * MATRIX_BYTES, "sha256", sha.hexdigest())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--header", type=Path, help="Reuse an existing 56,384-byte header")
    args = cli.parse_args()
    os.umask(0o077)
    extract(args.dest, args.header)
