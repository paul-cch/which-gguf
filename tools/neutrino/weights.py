"""Read the pinned Neutrino-2 server file on CPU in small batches.

The dense decoder and layout are Daniel Oliveira's (see LICENSE and README).
Powered by Neutrino, Fermion Research.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PINS = json.loads(Path(__file__).with_name("pinned.json").read_bytes())
DECODER = "14d54ab23d531bf15abe52fc138a84b2d35261203240d2b325ec137817f8610e"
WEIGHTS = "neutrino-2-server.weights"
ATTRIBUTION = "Powered by Neutrino, Fermion Research"
NOTICES = ("LICENSE.md", "LICENSE-APACHE-2.0.txt", "NOTICE")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def open_source(directory: Path, decoder: Path):
    require(sys.byteorder == "little", "requires little-endian CPU")
    require(digest(decoder) == DECODER, "unexpected decoder version")
    path = directory / WEIGHTS
    pin = PINS["weights"]
    require(
        path.stat().st_size == pin["bytes"] and digest(path) == pin["sha256"],
        f"wrong source file: {path}",
    )
    for name in (*NOTICES, "tokenizer.json", "chat_template.jinja", "config.json"):
        require(digest(directory / name) == PINS["files"][name], f"unexpected {name}")
    spec = importlib.util.spec_from_file_location("decoder", decoder)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    # Use the model repo's template. The wheel has an older identity string.
    ref.tokenizer_dir = lambda: directory
    return ref, ref.Weights(path)


def vocab_chunks(ref, weights, name, rows=1024):
    """Split the four tiers in lockstep, preserving the original token order.

    Every group of four tokens has one byte of tier selectors. Split that
    byte stream first and consume exactly as many rows of each tier as each
    group requests. Both reference decoders can then read one piece at a time.
    """
    raw, meta = weights.raw(name, "vocab_v51")
    raw = memoryview(raw)
    m = meta[3]
    cols, start, n4, n3, nt = (
        m[k] for k in ("C", "vb_start", "n_q4", "n_q3", "n_tail")
    )
    require(
        rows > 0 and rows % 4 == 0 and start % 4 == 0 and n4 + n3 + nt == start,
        "invalid tiers",
    )
    require(
        cols % ref.TILE == 0 and cols % m["q4_g"] == 0 and cols % m["q3_g"] == 0,
        "row width",
    )
    # Row counts and strides in the six consecutive data streams.
    streams = [
        (0, cols * 4 // 8),
        (0, 2 * cols // m["q4_g"]),
        (1, cols * 3 // 8),
        (1, 2 * cols // m["q3_g"]),
        (2, cols // ref.TILE * 18 * m["tail_r"]),
        (2, 2),
    ]
    sizes = [n4, n3, nt]
    pos = start // 4
    offsets = []
    for tier, stride in streams:
        offsets.append(pos)
        pos += sizes[tier] * stride
    special = m["NV"] - start
    require(
        special >= 0 and pos + special * cols * 2 == len(raw), f"{name}: payload size"
    )
    cursor = [0, 0, 0]
    for first in range(0, start, rows):
        last = min(first + rows, start)
        ids = raw[first // 4 : last // 4]
        codes = ref.unpack_bits(np.frombuffer(ids, dtype=np.uint8), last - first, 2)
        counts = np.bincount(codes, minlength=3).tolist()
        require(len(counts) == 3, "unknown tier")
        parts = [ids]
        for (tier, stride), base in zip(streams, offsets, strict=True):
            end = cursor[tier] + counts[tier]
            require(end <= sizes[tier], "tier overflow")
            parts.append(raw[base + cursor[tier] * stride : base + end * stride])
        cursor = [a + b for a, b in zip(cursor, counts, strict=True)]
        if last == start:
            parts.append(raw[pos:])
        n = last - first
        desc = dict(
            m,
            NV=n + (special if last == start else 0),
            vb_start=n,
            n_q4=counts[0],
            n_q3=counts[1],
            n_tail=counts[2],
        )
        yield first, b"".join(parts), desc
    require(cursor == sizes, f"{name}: incomplete token table")


def decode_vocab(ref, name, book, blob, desc):
    piece = SimpleNamespace(
        raw=lambda *_: (np.frombuffer(blob, np.uint8), [None] * 3 + [desc])
    )
    return ref.decode_vocab(piece, name, book)
