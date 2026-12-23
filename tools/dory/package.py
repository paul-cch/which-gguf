"""Pack a Dory Linux build with pinned license texts, checksums and runtime requirements."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import os
import re
import subprocess as sp
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIN = "c7a2009584dce855eb7dece379010e89f1ceb521"
ROOT = "llama.cpp-dory"
PROGRAMS = ("llama-cli", "llama-server", "llama-fit-params")
ISA = ("sse4.2", "avx", "avx2", "bmi2", "f16c", "fma")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def cmd(*args, **kwargs):
    return sp.check_output(
        args, stderr=sp.STDOUT, text=True, timeout=90, **kwargs
    ).strip()


def licenses(src):
    text = {}
    for filename in (
        "LICENSE",
        "licenses/LICENSE-jsonhpp",
        "vendor/hash/rotate-bits/LICENSE.md",
        "vendor/hash/xxhash/LICENSE",
        "vendor/hash/sha256/LICENSE",
        "vendor/cpp-httplib/LICENSE",
    ):
        text[filename] = (src / filename).read_text()
    for filename in (
        "vendor/hash/xxhash/xxhash.c",
        "vendor/hash/sha1/sha1.c",
        "vendor/hash/sha256/sha256.c",
        "common/base64.hpp",
    ):
        doc = (src / filename).read_text()
        text[filename] = doc[: doc.index("*/") + 2]
    for filename in ("vendor/miniaudio/miniaudio.h", "vendor/stb/stb_image.h"):
        doc = (src / filename).read_text()
        text[filename] = doc[doc.rindex("This software is available") :]
    doc = (src / "vendor/sheredom/subprocess.h").read_text()
    text["vendor/sheredom/subprocess.h"] = doc[: doc.index("#ifndef")]
    doc = (src / "ggml/src/ggml-cpu/llamafile/sgemm.cpp").read_text()
    text["llamafile/sgemm.cpp"] = doc[: doc.index("\n\n")]
    doc = (src / "ggml/src/ggml-cpu/ops.cpp").read_text()
    copyright = next(s for s in doc.splitlines() if "Jeffrey Quesnelle" in s)
    text["YaRN in ggml-cpu/ops.cpp"] = (
        copyright + "\n\n" + text["LICENSE"].split("\n\n", 2)[-1]
    )
    text["ggllm.cpp in src/llama-vocab.cpp"] = (
        HERE / "licenses/ggllm-MIT.txt"
    ).read_text()
    doc = (src / "vendor/nlohmann/json.hpp").read_text()
    text["vendor/nlohmann/json.hpp"] = "\n".join(
        sorted({s for s in doc.splitlines() if s.startswith("// SPDX-")})
    )
    doc = (src / "vendor/cpp-httplib/httplib.h").read_text()
    text["vendor/cpp-httplib/httplib.h"] = doc[: doc.index("#ifndef")]
    all_text = (
        "\n\n".join(
            k + "\n" + "=" * len(k) + "\n\n" + v.strip() for k, v in text.items()
        )
        + "\n"
    )
    for credit in (
        "Mozilla Foundation",
        "Yuji Hirose",
        "Yann Collet",
        "Steve Reid",
        "Niels Lohmann",
        "Abseil Authors",
        "Sean Barrett",
        "David Reid",
        "cmp-nct",
        "Igor Pavlov",
        "William Casarin",
    ):
        require(credit in all_text, "Check attribution for " + credit)
    return all_text.encode()


def inspect(exe, home):
    data = exe.read_bytes()
    require(
        data.startswith(b"\x7fELF\x02\x01")
        and not any(
            s in data
            for s in (
                b"/home/",
                b"/Users/",
                b"/root/",
                b"/tmp/",
                b"/scratch/",
                b".work/dory/",
            )
        ),
        "Check embedded paths in " + exe.name,
    )
    dyn = cmd("readelf", "-Wd", exe)
    require(
        "RPATH" not in dyn and "RUNPATH" not in dyn and "BIND_NOW" in dyn,
        "Check dynamic linker flags",
    )
    ph = cmd("readelf", "-Wl", exe)
    require(
        "GNU_RELRO" in ph and re.search(r"GNU_STACK\s+.*\sRW\s", ph),
        "Check stack and relocation protection",
    )
    deps = set(re.findall(r"Shared library: \[([^\]]+)\]", dyn))
    require(
        deps
        and deps
        <= {
            "libc.so.6",
            "libm.so.6",
            "libgcc_s.so.1",
            "libgomp.so.1",
            "libstdc++.so.6",
            "ld-linux-x86-64.so.2",
            "libdl.so.2",
            "libpthread.so.0",
            "librt.so.1",
        },
        "Review runtime dependencies",
    )
    clean = {
        "PATH": os.defpath,
        "LC_ALL": "C",
        "HOME": str(home),
        "HF_HUB_OFFLINE": "1",
        "OMP_NUM_THREADS": "2",
    }
    require("not found" not in cmd("ldd", exe, env=clean), "Unresolved libraries")
    version = cmd(exe, "--version", env=clean)
    require(PIN[:7] in version, "Unexpected version")
    help_text = cmd(exe, "--help", env=clean)
    for option in (
        "--offline",
        "--no-repack",
        "--override-kv",
        "--cache-type-k",
        "--cache-type-v",
    ):
        require(option in help_text, "Missing " + option + " on " + exe.name)
    versions = re.findall(
        r"Name: (GLIBCXX|GLIBC|CXXABI|GOMP|OMP)_([0-9.]+)", cmd("readelf", "-WV", exe)
    )
    return data, deps, versions


def pack(src, build, output):
    require(
        cmd("git", "-C", src, "rev-parse", "HEAD") == PIN
        and not cmd("git", "-C", src, "status", "--porcelain"),
        "Use the clean pinned checkout",
    )
    epoch = int(cmd("git", "-C", src, "log", "-1", "--format=%ct"))
    require(not output.exists() and not output.is_symlink(), "Use a new archive path")
    flags = (build / "build.ninja").read_text()
    require(
        all("-m" + isa + " " in flags for isa in ISA)
        and not re.search(r"-m(?:arch=native|avx512|avxvnni|amx-)", flags),
        "Check CPU features",
    )
    entries = {
        "LICENSE": (src / "LICENSE").read_bytes(),
        "NOTICES.txt": licenses(src),
        "linux.sh": (HERE / "linux.sh").read_bytes(),
        "chat.sh": (HERE / "chat.sh").read_bytes(),
        "LICENSE-Which-GGUF": (HERE.parents[1] / "LICENSE").read_bytes(),
    }
    deps = set()
    needed = {}
    with tempfile.TemporaryDirectory() as td:
        home = Path(td)
        for file in PROGRAMS:
            dest = home / file
            cmd("strip", "--strip-unneeded", "-o", dest, build / "bin" / file)
            dest.chmod(0o755)
            data, libs, versions = inspect(dest, home)
            deps.update(libs)
            for name, v in versions:
                needed[name] = max(needed.get(name, ()), tuple(map(int, v.split("."))))
            entries["build/bin/" + file] = data
    symbols = [k + "_" + ".".join(str(n) for n in v) for k, v in sorted(needed.items())]
    require(
        "GLIBC" in needed and "GLIBCXX" in needed and "GOMP" in needed,
        "Missing library versions",
    )
    requirements = "\n".join(
        [
            "Linux x86-64 with SSE4.2, AVX, AVX2, BMI2, F16C and FMA.",
            "Runtime libraries: " + ", ".join(sorted(deps)),
            "Highest required symbol versions: " + ", ".join(symbols),
        ]
    )
    print(requirements, flush=True)
    guide = (HERE / "linux.md").read_text()
    before, start, rest = guide.partition("<!-- target -->")
    _, end, after = rest.partition("<!-- /target -->")
    require(start and end, "Runtime requirements block missing")
    entries["README.md"] = (before + requirements + after).encode()
    sums = "".join(
        hashlib.sha256(entries[name]).hexdigest() + "  " + name + "\n"
        for name in sorted(entries)
    )
    entries["SHA256SUMS"] = sums.encode()
    with (
        output.open("xb") as f,
        gzip.GzipFile(
            filename="", fileobj=f, mode="wb", mtime=epoch, compresslevel=6
        ) as g,
        tarfile.open(fileobj=g, mode="w|", format=tarfile.USTAR_FORMAT) as tar,
    ):
        for name, data in sorted(entries.items()):
            info = tarfile.TarInfo(ROOT + "/" + name)
            info.mtime = epoch
            info.mode = (
                0o755
                if name.startswith("build/bin/") or name.endswith(".sh")
                else 0o644
            )
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    with tarfile.open(output, mode="r:gz") as tar:
        require(
            tar.getnames() == [ROOT + "/" + n for n in sorted(entries)],
            "Unexpected archive content",
        )
        for member in tar:
            require(
                member.isfile()
                and tar.extractfile(member).read()
                == entries[member.name.split("/", 1)[1]],
                "Bad member",
            )
    print(
        output.name,
        output.stat().st_size,
        hashlib.sha256(output.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "build", "out"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    pack(args.source.resolve(), args.build.resolve(), args.out)
