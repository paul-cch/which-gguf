"""Package the independently built Neutrino-2 Vulkan tools for Linux x86-64."""

from __future__ import annotations

import argparse
import hashlib
import json
import lzma
import subprocess as sp
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
CPU = HERE.parent / "packed"
sys.path.insert(0, str(CPU))
import bundle

TOOLS = [*bundle.TOOLS, "test-backend-ops", "llama-fit-params"]
LIBS = [*bundle.LIBRARIES, "libggml-vulkan.so.1", "libllama-fit-params-impl.so"]


def read_files(base, binary):
    commit = sp.check_output(
        ["git", "-C", base, "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != bundle.SOURCES["base"]:
        raise ValueError("Use the pinned llama.cpp source.")
    extra = json.loads((HERE / "extra.json").read_bytes())
    if (
        hashlib.sha256((base / "ggml/src/ggml-cpu/ops.cpp").read_bytes()).hexdigest()
        != extra["runner"]
    ):
        raise ValueError("Check the CPU patch.")
    if (
        hashlib.sha256((base / "tests/test-backend-ops.cpp").read_bytes()).hexdigest()
        != extra["tester"]
    ):
        raise ValueError("Check the backend test patch.")
    files = bundle.binaries(binary, TOOLS, LIBS, system=("libvulkan.so.1",))
    files.update(bundle.notices(base))
    for name in ("neutrino", "run.py", "USAGE.md", "extra.json", "CHANGES.txt"):
        files[name] = (HERE / name).read_bytes()
    files["upstream.json"] = (CPU / "upstream.json").read_bytes()
    files["licenses/vulkan-headers.txt"] = (HERE / "headers.txt").read_bytes()
    files["which_gguf_device.py"] = (PROJECT / "which_gguf_device.py").read_bytes()
    files["shape.xz"] = (
        PROJECT / "data/neutrino-2/packed/trellis-shape.xz"
    ).read_bytes()
    shape = lzma.decompress(files["shape.xz"], memlimit=32 * 1024**2)
    if (
        hashlib.sha256(shape).hexdigest()
        != "6a616b7c3a958fa580ca735bb668611283486e5c917369ea488c96d92bbe25fc"
    ):
        raise ValueError("Check the shape-only template.")
    return bundle.seal(files)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("bin", type=Path)
    cli.add_argument("archive", type=Path)
    args = cli.parse_args()
    bundle.package(
        args.archive, read_files(args.source, args.bin), folder="neutrino-linux-vulkan"
    )
