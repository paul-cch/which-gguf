"""Bundle the Python device checker and its 70 weight-free inputs."""

from __future__ import annotations

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import fit


def build(dest):
    builds, raw = fit.catalog()
    for model in builds.values():
        fit.placements(model)
    contents = {
        "__main__.py": (
            b"import sys\n"
            b"if sys.argv[1:2] == ['--check-cache']:\n"
            b"    del sys.argv[1]\n    import context as tool\n"
            b"else:\n    import fit as tool\n"
            b"tool.main()\n"
        ),
        "fit.py": (HERE / "fit.py").read_bytes(),
        "context.py": (HERE / "context.py").read_bytes(),
        "plans.json": (ROOT / "docs/coding-models/plans.json").read_bytes(),
        "which_gguf_device.py": (ROOT / "which_gguf_device.py").read_bytes(),
        "LICENSE": (ROOT / "LICENSE").read_bytes(),
        fit.PACK: raw,
    }
    with zipfile.ZipFile(dest, "x") as archive:
        for path, data in contents.items():
            entry = zipfile.ZipInfo(path)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, data)
    print(hashlib.sha256(dest.read_bytes()).hexdigest(), dest.name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    build(cli.parse_args().output)
