"""Bundle the API with the unchanged Waitress Python sources and license."""

from __future__ import annotations

import argparse
import hashlib
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WAITRESS = "c56d67fd6e87c2ee598b76abdd4e96cfad1f24cacdea5078d382b1f9d7b5ed2e"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "waitress_wheel", type=Path, help="waitress-3.0.2-py3-none-any.whl"
    )
    cli.add_argument("--out", type=Path, default=ROOT / "dist/puli-server.pyz")
    args = cli.parse_args()
    if hashlib.sha256(args.waitress_wheel.read_bytes()).hexdigest() != WAITRESS:
        cli.error("Use the original Waitress 3.0.2 wheel from PyPI")
    files = {
        "__main__.py": (HERE / "run.py").read_bytes(),
        "app.py": (HERE / "app.py").read_bytes(),
        "engines.py": (HERE / "engines.py").read_bytes(),
        "LICENSE": (ROOT / "LICENSE").read_bytes(),
        "WAITRESS.txt": b"Waitress 3.0.2. Copyright Zope Foundation and Contributors.\nSee waitress/LICENSE.txt and individual source notices.\n",
    }
    with zipfile.ZipFile(args.waitress_wheel) as source:
        for name in source.namelist():
            if name.startswith("waitress/") and name.endswith(".py"):
                files[name] = source.read(name)
        files["waitress/LICENSE.txt"] = source.read(
            "waitress-3.0.2.dist-info/LICENSE.txt"
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.out, "w") as archive:
        for name, content in sorted(files.items()):
            entry = zipfile.ZipInfo(name)
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, content)
    print(
        args.out.name,
        args.out.stat().st_size,
        hashlib.sha256(args.out.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    main()
