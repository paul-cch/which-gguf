"""Verify three DeepSeek V4.1 Flash 1214 IQ4_NL table hashes from one local file."""

from __future__ import annotations

import argparse
import hashlib
import os
import stat
import struct
import sys
from pathlib import Path

PAYLOAD_BYTES = 110_595_290_400
SHA256 = {
    "ISTA-DASLab": "ddac0174e07f396ddf1933e651b6e595681cadee1bb8719179ccae79fd3c214a",
    "Unsloth standalone": "256e73f36ac06c9c8b72888e13665dada6b0fa4e563d5f63a2740a8e9eb724c2",
    "Unsloth shard 5": "64315411878314acf0910127e2c8693ad854d37517953218bf9570ac8bff5371",
}


def string(text: str) -> bytes:
    raw = text.encode("ascii")
    return struct.pack("<Q", len(raw)) + raw


def header(index: int, count: int, metadata: bool = False) -> bytes:
    """The actual little-endian GGUF headers, including the split numbers and padding."""
    data = struct.pack("<4sIQQ", b"GGUF", 3, 1, 5 if metadata else 3)
    if metadata:
        for key, value in (
            ("general.name", "DeepSeek-V4.1-Flash-1214 Engram tables"),
            ("general.description", "Shard 6 of 6 of every GSQ-RCO build"),
        ):
            data += string(key) + struct.pack("<I", 8) + string(value)
    data += string("split.no") + struct.pack("<IH", 2, index)
    data += string("split.count") + struct.pack("<IH", 2, count)
    data += string("split.tensors.count") + struct.pack("<Ii", 5, 1043)
    data += string("per_layer_token_embd.weight")
    data += struct.pack("<IQQIQ", 2, 256, 768022850, 20, 0)
    return data + bytes(-len(data) % 32)


HEADERS = {
    "ISTA-DASLab": header(5, 6, True),
    "Unsloth standalone": header(0, 1),
    "Unsloth shard 5": header(4, 5),
}


def verify(path: Path) -> str:
    """Read the payload once. Never modify it, copy it to disk or use the network."""
    if not path.is_file():
        raise ValueError("Choose a local file.")
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        width = before.st_size - PAYLOAD_BYTES
        if not stat.S_ISREG(before.st_mode) or width not in {
            len(h) for h in HEADERS.values()
        }:
            raise ValueError(
                "Unexpected size. Check the download and the IQ4_NL version."
            )
        actual = stream.read(width)
        label = next((name for name, h in HEADERS.items() if h == actual), None)
        if label is None:
            raise ValueError(
                "Unrecognized header. This check covers the three listed files only."
            )

        digests = {name: hashlib.sha256(h) for name, h in HEADERS.items()}
        total = 0
        while chunk := stream.read(4 * 1024**2):
            total += len(chunk)
            if total > PAYLOAD_BYTES:
                raise ValueError("The file grew during the check.")
            for digest in digests.values():
                digest.update(chunk)
            if total % (4 * 1024**3) == 0 and sys.stderr.isatty():
                print(
                    f"Checked {total / 1e9:.1f} of {PAYLOAD_BYTES / 1e9:.1f} GB",
                    file=sys.stderr,
                )
        after = os.fstat(stream.fileno())
        if total != PAYLOAD_BYTES or before.st_mtime_ns != after.st_mtime_ns:
            raise ValueError("The file changed during the check.")
    if not os.path.samestat(after, path.stat()):
        raise ValueError("The path changed during the check.")
    for name, digest in digests.items():
        if digest.hexdigest() != SHA256[name]:
            raise ValueError(
                f"SHA-256 mismatch for {name}. Do not use this file as a replacement."
            )
    return label


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "table", type=Path, help="Local IQ4_NL table or Unsloth IQ1 shard 5"
    )
    args = parser.parse_args()
    try:
        label = verify(args.table)
    except (ValueError, OSError) as exc:
        print(f"Check failed. {exc}", file=sys.stderr)
        return 1
    print(f"Verified the {label} file and {PAYLOAD_BYTES:,} tensor bytes.")
    print("All three published SHA-256 values match with their respective headers.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
