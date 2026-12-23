"""Build the eight calibration images and four held-out checks from a pinned archive."""

import argparse
import hashlib
import pathlib
import struct
import sys
import tarfile

from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "vision"))
from evaluate import ARCHIVE, RELEASE, digest

CALIBRATE = [
    "coins.png",
    "text.png",
    "rocket.jpg",
    "brick.png",
    "coffee.png",
    "color.png",
    "motorcycle_left.png",
    "astronaut.png",
]
CHECK = ["page.png", "chelsea.png", "camera.png", "hubble_deep_field.jpg"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=pathlib.Path, help=RELEASE)
    parser.add_argument("output", type=pathlib.Path)
    args = parser.parse_args()
    if digest(args.archive) != ARCHIVE:
        raise ValueError(f"Expected scikit-image 0.26.0 from {RELEASE}")
    args.output.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.archive, "r:gz") as archive:
        for index, name in enumerate(CALIBRATE + CHECK):
            path = f"scikit_image-0.26.0/src/skimage/data/{name}"
            with archive.extractfile(path) as src:
                image = Image.open(src).convert("RGB")
            image.thumbnail((480, 480), Image.Resampling.LANCZOS)
            payload = struct.pack("<II", *image.size) + image.tobytes()
            subset = "cal" if name in CALIBRATE else "test"
            file = args.output / f"{subset}-{index:02}.rgb"
            file.write_bytes(payload)
            print(file.name, name, *image.size, hashlib.sha256(payload).hexdigest())


if __name__ == "__main__":
    main()
