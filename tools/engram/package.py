"""Turn a verified PLE file into the second shard of a Qwen4 GGUF pair."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import struct
from pathlib import Path

from convert import FORMATS, HEADER, HEADER_SHA, HERE, ROWS, hash_bytes, output, sha

PAIR = "Qwen4-35B-A3B-Engram-UD-Q3_K_XL"
FIRST = PAIR + "-00001-of-00002.gguf"
SECOND = PAIR + "-00002-of-00002.gguf"
TABLES = {"UD-Q3_K_XL": "Q2_0", "UD-IQ2_XXS": "PTQ1_0"}
# Both UD-Q3_K_XL and UD-IQ2_XXS first shards declare 911 local tensors
# and 912 total. The standalone BF16 PLE carries an older total of 882.
TENSORS = 912


def numbered(header, table="Q2_0"):
    original = header[:161] + struct.pack("<I", 30) + header[165:]
    if (
        hash_bytes(original) != HEADER_SHA
        or struct.unpack_from("<I", header, 161)[0] != FORMATS[table][0]
    ):
        raise ValueError("Unexpected input header")
    data = bytearray(header)
    for name, kind, fmt, old, new in (
        (b"split.no", 2, "<H", 0, 1),
        (b"split.count", 2, "<H", 1, 2),
        (b"split.tensors.count", 5, "<i", 882, TENSORS),
    ):
        key = struct.pack("<Q", len(name)) + name + struct.pack("<I", kind)
        offset = header.index(key) + len(key)
        if struct.unpack_from(fmt, header, offset)[0] != old:
            raise ValueError("Unexpected split metadata")
        struct.pack_into(fmt, data, offset, new)
    if sum(a != b for a, b in zip(header, data, strict=True)) != 3:
        raise ValueError("Unexpected changes")
    return bytes(data)


class NumberedShard(io.RawIOBase):
    """Expose the new header followed by the unmodified payload without a second copy."""

    def __init__(self, path, table="Q2_0"):
        if path.stat().st_size != HEADER + ROWS * FORMATS[table][1]:
            raise ValueError("Wrong length")
        self.raw = path.open("rb", buffering=0)
        try:
            self.header = numbered(self.raw.read(HEADER), table)
        except Exception:
            self.raw.close()
            raise
        self.raw.seek(0)

    def close(self):
        if hasattr(self, "raw"):
            self.raw.close()
        super().close()

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.raw.tell()

    def seek(self, offset, whence=0):
        return self.raw.seek(offset, whence)

    def readinto(self, data):
        start = self.tell()
        size = self.raw.readinto(data)
        if start < HEADER:
            count = min(size, HEADER - start)
            memoryview(data)[:count] = self.header[start : start + count]
        return size


def open_shard(table="Q2_0"):
    path = output(table)
    manifest = json.loads((HERE / "encoding.json").read_bytes())
    if sha(path) != manifest["sha256"][table]:
        raise ValueError("Table checksum changed")
    return io.BufferedReader(NumberedShard(path, table), buffer_size=2**20)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--dest", type=Path, help="Output directory. Omit for a digest only."
    )
    cli.add_argument("--quant", choices=TABLES, default="UD-Q3_K_XL")
    args = cli.parse_args()
    table = TABLES[args.quant]
    second = SECOND.replace("UD-Q3_K_XL", args.quant)
    with open_shard(table) as stream:
        if args.dest is not None:
            args.dest.mkdir(parents=True, exist_ok=True)
            dest = args.dest / second
            if (
                shutil.disk_usage(args.dest).free
                < HEADER + ROWS * FORMATS[table][1] + 2**30
            ):
                raise OSError("Insufficient disk space")
            with dest.open("xb") as out:
                shutil.copyfileobj(stream, out, length=2**20)
            stream.seek(0)
        signature = hashlib.file_digest(stream, "sha256").hexdigest()
        if args.dest is not None and sha(dest) != signature:
            raise ValueError("Copied file digest mismatch")
    print(signature, second, sep="  ")


if __name__ == "__main__":
    main()
