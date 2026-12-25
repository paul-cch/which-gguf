"""Build the offline sizing tool from a stripped header and the original notices."""

import argparse
import hashlib
import json
import lzma
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PINS = json.loads((HERE / "pinned.json").read_bytes())
SHAPE = "9a3168b6b489bad7da1cc1d7a53a26e9246faf5db26a24f63a4a56b01b3d8dfa"
DEVICE = "b6c6264f52ab8c39f37f9bd5273daa7986f836cd14e692f13278db87e6394008"
CREDIT = """Sizing template for Neutrino-2 by Fermion Research.
Powered by Neutrino, Fermion Research

Paulccg generated the template from an independent conversion with Daniel
Oliveira's decoder. It preserves dimensions, tensor names and storage types.
It omits weight data, uses numbered token placeholders and removes the chat
template. See model/ for the original notices and license. These apply to
the model and derivatives. See LICENSE for the Which GGUF? planner code.
"""


def checked(file, expected):
    data = file.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected digest for {file.name}")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shape", type=Path)
    parser.add_argument("original", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--root", type=Path, default=HERE.parents[1], help="Which GGUF? repository root"
    )
    a = parser.parse_args()
    files = {
        "__main__.py": (HERE / "fit.py").read_bytes(),
        "which_gguf_device.py": checked(a.root / "which_gguf_device.py", DEVICE),
        "LICENSE": (a.root / "LICENSE").read_bytes(),
        "CHANGES.txt": CREDIT.encode(),
        "shape.xz": lzma.compress(checked(a.shape, SHAPE), preset=4),
    }
    for n in ("NOTICE", "LICENSE.md", "LICENSE-APACHE-2.0.txt"):
        files["model/" + n] = checked(a.original / n, PINS["files"][n])
    with zipfile.ZipFile(a.output, "x") as z:
        for name, data in files.items():
            entry = zipfile.ZipInfo(name)
            entry.external_attr = 0o100644 << 16
            z.writestr(entry, data)
    print(
        hashlib.sha256(a.output.read_bytes()).hexdigest(),
        a.output.name,
        a.output.stat().st_size,
        "bytes",
    )


if __name__ == "__main__":
    main()
