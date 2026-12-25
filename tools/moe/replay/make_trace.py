"""Combine b13638 single-token CPU routes with the matching one-device MCT1 header."""

from __future__ import annotations

import argparse
import hashlib
import struct
import sys
from pathlib import Path

# Physical groups for these exact GGUFs. Includes per-expert scale vectors
# in the host byte count even though b13638 omits them from the stride list.
SPECS = {
    "qwen4": (
        41,
        256,
        [*range(40)],
        [
            (list(range(24)), [270336, 270336, 303104], 0),
            (list(range(24, 32)), [303104, 303104, 335872], 0),
            (list(range(32, 40)), [335872, 335872, 401408], 0),
        ],
    ),
    "inkling": (
        48,
        128,
        [*range(18), *range(24, 48), *range(18, 24)],
        [
            (list(range(20)), [2985984, 1492992], 8),
            ([20, 21], [3649536, 1824768], 0),
            ([22], [2985984, 1824768], 0),
            ([23], [2820096, 1492992], 0),
        ],
    ),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def normalize(header, name):
    """Check all layout fields. Replace variable free memory with a unit split."""
    layers, experts, _, groups = SPECS[name]
    top = 8
    require(16 <= len(header) <= 8192, "Expected only the fit header")
    require(
        struct.unpack_from("<4s3I", header) == (b"MCT1", layers, top, len(groups)),
        "Wrong layout",
    )
    projected = [
        (sum(strides) + extra) * len(ids) * experts for ids, strides, extra in groups
    ]
    res = bytearray(header)
    at = 16
    for (ids, strides, _), size in zip(groups, projected, strict=True):
        expected = [0, experts, len(ids), *ids]
        require(
            list(struct.unpack_from(f"<{len(expected)}I", header, at)) == expected,
            "Wrong device or layer group",
        )
        at += 4 * len(expected)
        free, total, host, dev, align, n = struct.unpack_from("<ddQQQI", header, at)
        require(
            0 < free == total < 2**55
            and (host, dev, align, n) == (size, sum(projected), 128, len(strides)),
            "Unexpected split, size or alignment",
        )
        struct.pack_into("<dd", res, at, 1.0, 1.0)
        at += 44
        require(
            list(struct.unpack_from(f"<{n}Q", header, at)) == strides,
            "Different expert tensors",
        )
        at += 8 * n
    require(at == len(header), "Trailing data in header")
    return bytes(res)


def inspect(records, name, steps):
    """Validate all CPU lookups and return just the selected IDs for compact distribution."""
    _, experts, order, _ = SPECS[name]
    require(
        1 <= steps <= 2048 and len(records) == len(order) * steps * 44,
        "Wrong number of single-token lookups",
    )
    result = bytearray()
    for i, (il, top, n, *ids) in enumerate(struct.iter_unpack("<11I", records)):
        require(
            il == order[i % len(order)] and top == n == 8,
            "Unexpected layer order or width",
        )
        require(len(set(ids)) == 8 and max(ids) < experts, "Invalid expert selection")
        result.extend(ids)
    return bytes(result)


def combine(header, records, name, steps):
    clean = normalize(header, name)
    inspect(records, name, steps)
    return clean + records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=SPECS)
    parser.add_argument("header", type=Path)
    parser.add_argument("records", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--steps", type=int, default=256)
    args = parser.parse_args()
    require(
        args.header.stat().st_size <= 8192
        and args.records.stat().st_size <= 16 * 1024**2,
        "File too large",
    )
    data = combine(
        args.header.read_bytes(), args.records.read_bytes(), args.model, args.steps
    )
    with args.out.open("xb") as f:
        f.write(data)
    print(sha(data), args.steps, "steps", len(data), "bytes")


if __name__ == "__main__":
    import os

    os.umask(0o077)
    try:
        main()
    except (OSError, ValueError, struct.error) as error:
        sys.exit(f"Cannot create trace. {error}")
