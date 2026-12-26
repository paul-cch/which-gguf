"""Build the offline Puli command from the six verified sizing templates."""

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from tools.puli.split import fit


def build(dest):
    fit.catalog()
    entries = {
        "__main__.py": HERE / "fit.py",
        "models.json": HERE / "models.json",
        "sizing.zip": HERE / "sizing.zip",
        "LICENSE": ROOT / "LICENSE",
        "which_gguf_device.py": ROOT / "which_gguf_device.py",
        "which_gguf_pick.py": ROOT / "which_gguf_pick.py",
    }
    with zipfile.ZipFile(dest, "x") as archive:
        for name, path in entries.items():
            entry = zipfile.ZipInfo(name)
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, path.read_bytes())
    print(dest.name, dest.stat().st_size, hashlib.sha256(dest.read_bytes()).hexdigest())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    build(cli.parse_args().out)
