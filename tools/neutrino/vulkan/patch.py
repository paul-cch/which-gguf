"""Apply Daniel Oliveira's Vulkan port and the Which GGUF? CPU optimizations.

Powered by Neutrino, Fermion Research.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess as sp
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CPU = HERE.parent / "packed"
sys.path.insert(0, str(CPU))
import prepare

EXTRA = json.loads((HERE / "extra.json").read_bytes())


def check(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"{path.name} differs from the tested version")


def apply(source, local=None):
    """Check the format patches, then add optimizations 4–10 and draft support."""

    def git(*args, data=None):
        return sp.check_output(
            ["git", "-C", source, "-c", "core.hooksPath=/dev/null", *args], input=data
        ).strip()

    check(CPU / "upstream.json", EXTRA["base_patches"])
    if any(prepare.PINS[k] != EXTRA[k] for k in ("repo", "revision", "base")):
        raise ValueError("Check upstream and llama.cpp revisions")
    extra = []
    for item in EXTRA["patches"]:
        data = prepare.fetch(item, local)
        if git("hash-object", "--stdin", data=data).decode() != item["blob"]:
            raise ValueError(f"Check {item['path']}")
        extra.append(data)
    prepare.apply(source, local)
    for data in extra:
        git("apply", "--check", "-", data=data)
        git("apply", "-", data=data)
    target = source / "ggml/src/ggml-cpu"
    check(target / "ops.cpp", EXTRA["before"])
    for name in ("trellis.h", "nf.h"):
        if (target / name).exists():
            raise ValueError(f"Unexpected {name} in the source")
        shutil.copyfile(CPU / name, target / name)
    git("apply", "--whitespace=error", str(CPU / "avx2.patch"))
    check(target / "ops.cpp", EXTRA["after"])
    check(HERE / "backend.patch", EXTRA["backend"])
    git("apply", "--whitespace=error", str(HERE / "backend.patch"))
    check(target / "ops.cpp", EXTRA["runner"])
    check(source / "tests/test-backend-ops.cpp", EXTRA["tester"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument(
        "--patches", type=Path, help="directory with the twelve original patches"
    )
    a = cli.parse_args()
    apply(a.source.resolve(), a.patches)
    print("Verified 12 port patches and applied the AVX2 and backend patches.")
