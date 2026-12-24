"""Reconstruct the original .tern hashes from the final PTQ1_0 split, without ggml."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

MANIFEST = "ba793eeceadd148d380ef3508f729cffa56b3bbf9aac36b3d57ad579f739123e"
HEADER = "d2707a10da6fa318a6ea8716d913af844d1b9a18bfc6f2488f25a2fe00401c1d"
SHARDS = 128
ROWS = 1_250_028
WIDTH = 128
BLOCK_BYTES = 28
BATCH = 20000  # a multiple of five so groups never straddle batches


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digits():
    # ggml stores ceil(x * 256 / 243). Invert that map with floor.
    encoded = np.arange(256, dtype=np.uint16)
    raw = (encoded * 243) // 256
    valid = (raw * 256 + 242) // 243 == encoded
    trits = ((raw[:, None] // np.array([81, 27, 9, 3, 1])) % 3).astype(np.uint8)
    return trits, valid, valid & (raw % 3 == 0)


CODES, VALID, TAIL = digits()


def unpack(blocks):
    count = len(blocks)
    # First five 16-wide groups, then five eights, then four pairs.
    require(
        VALID[blocks[:, :24]].all() and TAIL[blocks[:, 24:26]].all(), "Bad PTQ1 code"
    )
    out = np.empty((count, WIDTH), dtype=np.uint8)
    for begin, end, size, groups in [(0, 16, 16, 5), (16, 24, 8, 5), (24, 26, 2, 4)]:
        offset = begin * 5
        target = out[:, offset : offset + size * groups].reshape(count, groups, size)
        target[:] = CODES[blocks[:, begin:end], :groups].transpose(0, 2, 1)
    return out


def recover(stream, sha):
    # The source bitstream is contiguous across all rows. It puts the first
    # trit in the least significant digit and appends every FP16 scale at EOF.
    h = hashlib.sha256()
    scales = bytearray()
    for start in range(0, ROWS, BATCH):
        count = min(BATCH, ROWS - start)
        raw = stream.read(count * BLOCK_BYTES)
        sha.update(raw)
        blocks = np.frombuffer(raw, np.uint8).reshape(count, BLOCK_BYTES)
        scale = blocks[:, 26:].copy().view("<f2")
        require(
            np.isfinite(scale).all() and (scale > 0).all(),
            "Non-positive or invalid scale",
        )
        scales.extend(scale.tobytes())
        trits = unpack(blocks).reshape(-1)
        if trits.size % 5:
            trits = np.pad(trits, (0, 5 - trits.size % 5))
        values = trits.reshape(-1, 5) @ np.array([1, 3, 9, 27, 81], dtype=np.uint8)
        h.update(values)
    h.update(scales)
    return h.hexdigest()


def verify(gguf, manifest):
    text = manifest.read_bytes()
    require(hashlib.sha256(text).hexdigest() == MANIFEST, "Different source manifest")
    pins = {line[66:]: line[:64] for line in text.decode().splitlines()}
    require(
        gguf.stat().st_size == 192 + BLOCK_BYTES * ROWS * SHARDS,
        "Missing or extra rows",
    )
    with gguf.open("rb") as stream:
        sha = hashlib.sha256(stream.read(192))
        require(sha.hexdigest() == HEADER, "Unexpected part 3 header")
        for i in range(SHARDS):
            name = f"lookup/{i:03d}.tern"
            require(recover(stream, sha) == pins[name], f"Could not recover {name}")
        require(not stream.read(1), "Trailing data")
    return {
        "source_manifest_sha256": MANIFEST,
        "split_sha256": sha.hexdigest(),
        "matched_originals": SHARDS,
        "rows": ROWS * SHARDS,
        "values": WIDTH * ROWS * SHARDS,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("gguf", type=Path, help="Part 3 from the mixed IQ2_XS model")
    cli.add_argument(
        "manifest", type=Path, help="LoyalAI/Pack-of-Pups SHA256SUMS at 0fd0bfd"
    )
    args = cli.parse_args()
    print(json.dumps(verify(args.gguf, args.manifest), indent=2))
