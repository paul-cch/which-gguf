"""Package the device planner for offline use with a local llama-fit-params."""

import hashlib
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    source = (ROOT / "which_gguf_device.py").read_bytes()
    pack = ROOT / "data/gguf-templates.tar.xz"
    raw = pack.read_bytes()
    digest = re.search(rb'^SHA256 = "([0-9a-f]{64})"$', source, re.MULTILINE)[1].decode()
    if digest != hashlib.sha256(raw).hexdigest():
        raise ValueError("Check the generated archive digest against the device command")
    target = ROOT / "dist/which-gguf-device.pyz"
    target.parent.mkdir(exist_ok=True)
    members = [("__main__.py", source), (pack.name, raw)]
    for name in ("LICENSE", "which_gguf.py", "which_gguf_hub.py", "which_gguf_pick.py"):
        members.append((name, (ROOT / name).read_bytes()))
    with zipfile.ZipFile(target, "w") as archive:
        for path, data in members:
            entry = zipfile.ZipInfo(path)
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, data)
    print(target.name, target.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
