"""Pack the local CPU benchmark, common server client and license into one zipapp."""

import hashlib
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    target = ROOT / "dist/gguf-mtp-bench.pyz"
    target.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(target, "w") as archive:
        for name, path in [
            ("__main__.py", HERE / "bench.py"),
            ("runtime.py", HERE / "runtime.py"),
            ("chartqa.py", HERE.parent / "vision/chartqa.py"),
            ("LICENSE", ROOT / "LICENSE"),
        ]:
            info = zipfile.ZipInfo(name)
            info.external_attr = 0o100644 << 16
            archive.writestr(info, path.read_bytes())
    print(
        target.name,
        target.stat().st_size,
        hashlib.sha256(target.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    main()
