"""Build the small Python zipapp. No weights or native binaries are included."""

import argparse
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CASES = ROOT / "docs/neutrino-cpu/vision/cases"


def build(target):
    paths = {
        "__main__.py": HERE / "image.py",
        "LICENSE": ROOT / "LICENSE",
        "cases/cases.json": CASES / "cases.json",
    }
    for i in range(1, 17):
        paths[f"cases/{i:02}.png"] = CASES / f"{i:02}.png"
    with zipfile.ZipFile(target, "x") as archive:
        for name, path in paths.items():
            entry = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, path.read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    build(parser.parse_args().target)
