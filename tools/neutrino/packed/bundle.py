"""Assemble a local Linux package for the packed build with its notices."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import re
import subprocess as sp
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = json.loads((HERE / "upstream.json").read_bytes())
TOOLS = ["llama-cli", "llama-server", "llama-bench"]
LIBRARIES = [
    "libggml-base.so.1",
    "libggml-cpu.so.1",
    "libggml.so.1",
    "libllama.so.1",
    "libllama-common.so.1",
    "libllama-server-impl.so",
    "libllama-cli-impl.so",
    "libllama-bench-impl.so",
    "libmtmd.so.1",
]


def binaries(binary, tools, libraries, *, profile=None, system=()):
    files = {}
    for name in tools + libraries + (["profile"] if profile is not None else []):
        p = profile if name == "profile" else (binary / name).resolve()
        if name != "profile" and p.parent != binary.resolve():
            raise ValueError(f"Unexpected symlink for {name}")
        attrs = sp.check_output(["readelf", "-d", p], text=True)
        paths = re.findall(r"\((?:RUNPATH|RPATH)\).+?\[([^]]*)\]", attrs)
        if paths != ["$ORIGIN"]:
            raise ValueError(f"Rebuild {name} with a library path of $ORIGIN")
        needed = re.findall(r"\(NEEDED\).+?\[([^]]*)\]", attrs)
        external = set(needed) - set(libraries) - set(system)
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
    return files


def notices(base):
    files = {}
    for name in ("NOTICE", "LICENSE.md", "LICENSE-APACHE-2.0.txt"):
        files["licenses/model/" + name] = (
            HERE.parents[2] / "data/neutrino-2" / name
        ).read_bytes()
    files["licenses/which-gguf.txt"] = (HERE.parents[2] / "LICENSE").read_bytes()
    files["licenses/decoder.txt"] = (HERE.parent / "LICENSE").read_bytes()
    for name, path in {
        "llama.cpp": "LICENSE",
        "json": "licenses/LICENSE-jsonhpp",
        "cpp-httplib": "vendor/cpp-httplib/LICENSE",
        "rotate-bits": "vendor/hash/rotate-bits/LICENSE.md",
    }.items():
        files["licenses/" + name + ".txt"] = (base / path).read_bytes()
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
    files["licenses/public-domain.txt"] = (
        b"Public-domain components of the pinned llama.cpp build\n\n"
        b"SHA-1 by Steve Reid\nSHA-256 by Igor Pavlov, based on code from Wei Dai\n"
        b"miniaudio by David Reid, alternative 1\nstb_image by Sean Barrett and contributors, alternative B\n"
        b"subprocess.h by Sheredom\n"
    )
    return files


def read_files(base, binary, profile):
    files = binaries(binary, TOOLS, LIBRARIES, profile=profile) | notices(base)
    for name in ("neutrino", "CHANGES.txt", "upstream.json", "USAGE.md"):
        files[name] = (HERE / name).read_bytes()
    return seal(files)


def seal(files):
    files["SHA256SUMS"] = "".join(
        hashlib.sha256(data).hexdigest() + "  " + key + "\n"
        for key, data in sorted(files.items())
    ).encode()
    return files


def package(archive, files, *, folder="neutrino-linux-avx2"):
    if not re.fullmatch(r"[a-z0-9-]+", folder):
        raise ValueError("Invalid archive folder")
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
            item = tarfile.TarInfo(folder + "/" + name)
            item.size = len(data)
            item.mode = (
                0o755 if name == "neutrino" or name.startswith("bin/") else 0o644
            )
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
    print("Powered by Neutrino, Fermion Research")
    print(hashlib.sha256(archive.read_bytes()).hexdigest(), archive.name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("bin", type=Path)
    cli.add_argument("profile", type=Path)
    cli.add_argument("archive", type=Path)
    a = cli.parse_args()
    base = sp.check_output(
        ["git", "-C", a.source, "rev-parse", "HEAD"], text=True
    ).strip()
    if base != SOURCES["base"]:
        cli.error("Use the pinned llama.cpp source.")
    package(a.archive, read_files(a.source, a.bin, a.profile))
