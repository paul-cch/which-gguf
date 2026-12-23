"""Prepare the first 12 human and 12 machine charts of the fixed evaluation sample."""

import argparse
import hashlib
import io
import struct
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision"))
from chartqa import sample


def prepare(source, output):
    cases = sample(source, pairs=12)
    output.mkdir()
    for i, (row, item) in enumerate(cases, 1):
        data = item["image"]["bytes"]
        with Image.open(io.BytesIO(data)) as decoded:
            image = decoded.convert("RGB")
        image.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
        payload = struct.pack("<II", *image.size) + image.tobytes()
        file = output / f"chart-{i:02}.rgb"
        with file.open("xb") as stream:
            stream.write(payload)
        print(
            file.name,
            row,
            *image.size,
            hashlib.sha256(data).hexdigest(),
            hashlib.sha256(payload).hexdigest(),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("parquet", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    prepare(args.parquet, args.output)
