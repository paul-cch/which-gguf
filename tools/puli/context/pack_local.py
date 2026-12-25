"""Build the standalone local llama-server check with Python 3.11 or later."""

import argparse
import io
import zipfile
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent


def pack():
    files = {
        "__main__.py": HERE / "local_recall.py",
        "long_prompt.py": HERE / "long_prompt.py",
        "probe.py": HERE / "probe.py",
        "prompts.json": HERE / "prompts.json",
        "LICENSE": HERE.parents[2] / "LICENSE",
    }
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        for name, file in sorted(files.items()):
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, file.read_bytes())
    return out.getvalue()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    body = pack()
    with args.out.open("xb") as f:
        f.write(body)
    print(sha256(body).hexdigest(), args.out.name)
