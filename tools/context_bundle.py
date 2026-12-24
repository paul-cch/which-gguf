"""Build the offline context calculator as a single Python zip application."""

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENTRY = b"""from which_gguf_context import main
import sys

sys.exit(main(["--offline", *sys.argv[1:]], prog="which-gguf-context.pyz"))
"""


def build(target):
    files = (
        "which_gguf.py",
        "which_gguf_context.py",
        "docs/catalog.json",
        "docs/context-length/plans.json",
        "LICENSE",
        "data/LICENSE.md",
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "w") as archive:
        for name in ("__main__.py", *files):
            entry = zipfile.ZipInfo(name)
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = 0o100644 << 16
            archive.writestr(
                entry, ENTRY if name == "__main__.py" else (ROOT / name).read_bytes()
            )


if __name__ == "__main__":
    path = ROOT / "dist/which-gguf-context.pyz"
    build(path)
    print(path.name, path.stat().st_size, "bytes")
