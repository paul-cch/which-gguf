"""Build the offline Qwen4 planner from verified headers. Never read a weight."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import struct
import subprocess
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).parent
TEMPLATE = "8a47123e3494a1e5f4fb9cb017978e6ee2f3c9b6f4fc1d4b043c91cbf5578ff0"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def prefix(path, ref):
    with path.open("rb") as f:
        header = f.read(ref["header_bytes"])
    if len(header) != ref["header_bytes"] or sha(header) != ref["header_sha256"]:
        raise ValueError(f"Unexpected header in {path.name}")
    return header


def bundle(first, table, shape):
    inputs = (HERE / "ple-files.json").read_bytes()
    spec = json.loads(inputs)
    raw = prefix(first, spec["first"])
    tables = spec["tables"]
    seed = prefix(table, tables["IQ4_NL"])
    with tempfile.TemporaryDirectory() as name:
        src, out = Path(name) / "first", Path(name) / "sizing"
        src.write_bytes(raw)
        result = subprocess.run(
            [shape, src, out], capture_output=True, check=True, timeout=60
        )
        if result.stdout.split() != [b"911", b"248320", b"11006560", b"76864"]:
            raise ValueError("Check the shape utility")
        template = out.read_bytes()
    if sha(template) != TEMPLATE:
        raise ValueError("Unexpected sizing metadata")
    parts = {
        "__main__.py": (HERE / "ple_fit.py").read_bytes(),
        "ple-files.json": inputs,
        "ple-first.template": template,
    }
    # The four real directories differ only in the scalar GGML type code.
    for key, entry in tables.items():
        data = seed[:161] + struct.pack("<I", entry["type"]) + seed[165:]
        if sha(data) != entry["header_sha256"]:
            raise ValueError(f"Generated prefix differs from {key}")
        parts[key + ".header"] = data
    buf = io.BytesIO()
    buf.write(b"#!/usr/bin/env python3\n")
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(parts.items()):
            info = zipfile.ZipInfo(name, (2026, 12, 25, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(
                info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9
            )
    return buf.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--first",
        required=True,
        type=Path,
        help="Original Unsloth part 1 or its header",
    )
    parser.add_argument(
        "--original",
        required=True,
        type=Path,
        help="Original IQ4_NL part 2 or its header",
    )
    parser.add_argument(
        "--shape", required=True, type=Path, help="Built from tools/shape.cpp"
    )
    parser.add_argument("--out", type=Path, required=True, help="New .pyz filename")
    args = parser.parse_args()
    data = bundle(args.first, args.original, args.shape.resolve(strict=True))
    with args.out.open("xb") as file:
        file.write(data)
    args.out.chmod(0o755)
    print(sha(data), args.out)


if __name__ == "__main__":
    main()
