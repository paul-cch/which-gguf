"""Assemble the offline prompt kit from local source and verified token counts."""

from __future__ import annotations

import argparse
import hashlib
import io
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def bundle():
    files = {
        "__main__.py": (HERE / "probe.py").read_bytes(),
        "long_prompt.py": (HERE / "long_prompt.py").read_bytes(),
        "prompts.json": (HERE / "prompts.json").read_bytes(),
        "LICENSE": (HERE.parents[2] / "LICENSE").read_bytes(),
    }
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data)
    return out.getvalue()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    body = bundle()
    with args.out.open("xb") as f:
        f.write(body)
    print(hashlib.sha256(body).hexdigest(), args.out.name)
