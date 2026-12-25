"""Assemble a local Linux package for the Puli TQ1_G build with its notices."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import re
import subprocess as sp
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prepare

TOOLS = ["llama-cli", "llama-server", "llama-bench", "llama-fit-params"]
LIBRARIES = [
    "libggml-base.so.1",
    "libggml-cpu.so.1",
    "libggml.so.1",
    "libllama.so.1",
    "libllama-common.so.1",
    "libllama-server-impl.so",
    "libllama-cli-impl.so",
    "libllama-bench-impl.so",
    "libllama-fit-params-impl.so",
    "libmtmd.so.1",
]


def read_files(root):
    base = root / "llama"
    binary = root / "build/bin"
    if (
        sp.check_output(["git", "-C", base, "rev-parse", "HEAD"], text=True).strip()
        != prepare.BASE
    ):
        raise ValueError("Check llama.cpp b13449")
    modified = json.loads((root / "patched.json").read_bytes())
    changed = sp.check_output(
        ["git", "-C", base, "diff", "--name-only", "HEAD"], text=True
    ).splitlines()
    if len(changed) != 31 or modified["modified"] != {
        k: hashlib.sha256((base / k).read_bytes()).hexdigest() for k in changed
    }:
        raise ValueError("Changed patched files")
    if (
        modified["source"] != prepare.BASE
        or modified["patch"] != prepare.CHECKS[prepare.PATCH][1]
    ):
        raise ValueError("Different source or patch")
    files = {}
    for name in TOOLS + LIBRARIES:
        p = (binary / name).resolve()
        if p.parent != binary.resolve():
            raise ValueError(f"Unexpected symlink for {name}")
        attrs = sp.check_output(["readelf", "-d", p], text=True)
        paths = re.findall(r"\((?:RUNPATH|RPATH)\).+?\[([^]]*)\]", attrs)
        if paths != ["$ORIGIN"]:
            raise ValueError(f"Rebuild {name} with a library path of $ORIGIN")
        needed = re.findall(r"\(NEEDED\).+?\[([^]]*)\]", attrs)
        external = set(needed) - set(LIBRARIES)
        if external - {
            "libstdc++.so.6",
            "libm.so.6",
            "libc.so.6",
            "libgcc_s.so.1",
            "libgomp.so.1",
            "libdl.so.2",
            "librt.so.1",
            "libpthread.so.0",
            "ld-linux-x86-64.so.2",
        }:
            raise ValueError(f"Review shared library dependencies for {name}")
        files["bin/" + name] = p.read_bytes()
    for name in ("puli", "check.py", "NOTICE.txt", "memory.csv", "USAGE.md"):
        files[name] = (HERE / name).read_bytes()
    for name in ("patched.json", "quant-tests.txt"):
        files[name] = (root / name).read_bytes()
    for name in prepare.CHECKS:
        b = prepare.verified(name, (root / "upstream" / name).read_bytes())
        if name != prepare.PATCH:
            files["licenses/loyal/" + name] = b
    files["licenses/which-gguf.txt"] = (HERE.parents[2] / "LICENSE").read_bytes()
    for name, path in {
        "llama.cpp": "LICENSE",
        "wuffs": "vendor/wuffs/LICENSE",
        "sha256": "vendor/hash/sha256/LICENSE",
        "xxhash-library": "vendor/hash/xxhash/LICENSE",
        "json": "licenses/LICENSE-jsonhpp",
        "cpp-httplib": "vendor/cpp-httplib/LICENSE",
        "rotate-bits": "vendor/hash/rotate-bits/LICENSE.md",
    }.items():
        files["licenses/" + name + ".txt"] = (base / path).read_bytes()
    audio = (base / "vendor/miniaudio/miniaudio.h").read_bytes()
    files["licenses/miniaudio.txt"] = audio[
        audio.rindex(
            b"This software is available as a choice of the following licenses."
        ) :
    ]
    files["licenses/sha1.txt"] = (base / "vendor/hash/sha1/sha1.c").read_bytes().split(
        b"Test Vectors"
    )[0] + b"*/\n"
    files["licenses/subprocess.txt"] = (
        base / "vendor/sheredom/subprocess.h"
    ).read_bytes().split(b"*/", 2)[1] + b"*/\n"
    notice = (
        (base / "vendor/hash/xxhash/xxhash.c").read_bytes().split(b"*/", 1)[0].strip()
    )
    if (
        not notice.startswith(b"/*")
        or b"Yann Collet" not in notice
        or b"DISCLAIMER" not in notice.upper()
    ):
        raise ValueError("Check xxHash attribution")
    files["licenses/xxhash.txt"] = notice + b"\n */\n"
    files["SHA256SUMS"] = "".join(
        hashlib.sha256(data).hexdigest() + "  " + key + "\n"
        for key, data in sorted(files.items())
    ).encode()
    return files


def package(archive, files):
    with (
        archive.open("xb") as stream,
        gzip.GzipFile(
            fileobj=stream, mode="wb", filename="", mtime=0, compresslevel=6
        ) as g,
        tarfile.open(fileobj=g, mode="w", format=tarfile.USTAR_FORMAT) as t,
    ):
        for name, data in sorted(files.items()):
            if not data:
                raise ValueError(name)
            item = tarfile.TarInfo("puli-tq1g-linux-avx2/" + name)
            item.size = len(data)
            item.mode = 0o755 if name == "puli" or name.startswith("bin/") else 0o644
            t.addfile(item, io.BytesIO(data))
    with tarfile.open(archive, mode="r:gz") as t:
        if len(t.getmembers()) != len(files):
            raise ValueError("count")
        for item in t:
            if (
                not item.isfile()
                or t.extractfile(item).read() != files[item.name.split("/", 1)[1]]
            ):
                raise ValueError(item.name)
    print(prepare.CREDIT)
    print(hashlib.sha256(archive.read_bytes()).hexdigest(), archive.name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("build_directory", type=Path)
    cli.add_argument("archive", type=Path)
    args = cli.parse_args()
    package(args.archive, read_files(args.build_directory))
