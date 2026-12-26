"""Package the local Linux preview. Human-provided runtime libraries stay separate."""

import argparse
import gzip
import hashlib
import io
import re
import subprocess
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def contents(exe):
    info = subprocess.check_output(["readelf", "-d", exe], text=True)
    libs = set(re.findall(r"Shared library: \[([^\]]+)\]", info))
    required = {
        "libggml-base.so.1",
        "libggml.so.1",
        "libllama.so.1",
        "libllama-common.so.1",
    }
    allowed = required | {
        "libstdc++.so.6",
        "libm.so.6",
        "libgcc_s.so.1",
        "libc.so.6",
        "ld-linux-x86-64.so.2",
    }
    if not required <= libs <= allowed or "RUNPATH" in info or "RPATH" in info:
        raise ValueError("Check the linked libraries and search path.")
    files = {
        p.name: p.read_bytes()
        for p in (
            HERE / "auto.py",
            HERE / "libraries.json",
            HERE / "llama-license.txt",
            HERE / "USAGE.md",
            ROOT / "LICENSE",
            ROOT / "which_gguf_device.py",
            ROOT / "data/moe-builds.csv",
            ROOT / "data/gguf-templates.tar.xz",
        )
    }
    files["DATA-LICENSE.md"] = (ROOT / "data/LICENSE.md").read_bytes()
    files["expert-plan"] = exe.read_bytes()
    if (
        not files["expert-plan"].startswith(b"\x7fELF\x02\x01")
        or files["expert-plan"][18:20] != b">\x00"
    ):
        raise ValueError("Expected a Linux x86-64 executable.")
    files["SHA256SUMS"] = "".join(
        digest(raw) + "  " + name + "\n" for name, raw in sorted(files.items())
    ).encode()
    return files


def package(exe, out):
    files = contents(exe)
    with (
        out.open("xb") as stream,
        gzip.GzipFile(
            filename="", fileobj=stream, mode="wb", mtime=0, compresslevel=9
        ) as compressed,
        tarfile.open(fileobj=compressed, mode="w", format=tarfile.USTAR_FORMAT) as tar,
    ):
        for name, raw in sorted(files.items()):
            entry = tarfile.TarInfo("expert-cache/" + name)
            entry.size = len(raw)
            entry.mode = 0o755 if name == "expert-plan" else 0o644
            tar.addfile(entry, io.BytesIO(raw))
    print(digest(out.read_bytes()), out.name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("executable", type=Path)
    cli.add_argument("archive", type=Path)
    args = cli.parse_args()
    package(args.executable, args.archive)
