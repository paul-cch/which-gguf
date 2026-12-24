"""Build the offline picker for Python 3.10+ as a single zip application."""

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENTRY = b"""from which_gguf import main
import sys

sys.exit(main(["--offline", *sys.argv[1:]]))
"""


def build(target):
    files = (
        "which_gguf.py",
        "docs/catalog.json",
        "docs/apple-metal.json.gz",
        "docs/vision.json",
        "docs/mtp/plans.json",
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
    path = ROOT / "dist/which-gguf.pyz"
    build(path)
    print(path.name, path.stat().st_size, "bytes")
