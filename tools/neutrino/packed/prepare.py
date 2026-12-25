"""Verify the pinned llama.cpp checkout and apply four published format patches.

An optional directory of local patches makes this step work offline.
Powered by Neutrino, Fermion Research.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess as sp
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PINS = json.loads((HERE / "upstream.json").read_bytes())


def fetch(item, local):
    name = Path(item["path"]).name
    if local is not None:
        data = (local / name).read_bytes()
    else:
        url = f"https://raw.githubusercontent.com/{PINS['repo']}/{PINS['revision']}/{item['path']}"
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read(1024 * 1024)
    if hashlib.sha256(data).hexdigest() != item["sha256"]:
        raise ValueError(f"{name} differs from the published patch")
    return data


def apply(source, local):
    def git(*args, data=None):
        return sp.check_output(
            ["git", "-C", source, "-c", "core.hooksPath=/dev/null", *args], input=data
        ).strip()

    if git("rev-parse", "HEAD").decode() != PINS["base"] or git(
        "status", "--porcelain", "--untracked-files=all", "--ignored"
    ):
        raise ValueError("Use a fresh llama.cpp v1.1.1 checkout")
    patches = []
    for item in PINS["patches"]:
        data = fetch(item, local)
        if git("hash-object", "--stdin", data=data).decode() != item["blob"]:
            raise ValueError(f"Check {item['path']}")
        patches.append(data)
    for data in patches:
        git("apply", "--check", "-", data=data)
        git("apply", "-", data=data)
    target = source / "ggml/src/ggml-cpu/ops.cpp"
    if hashlib.sha256(target.read_bytes()).hexdigest() != (
        "4a3e20bcaa226001ae538315f8d25665bea1923f46eb78cafa23928cd656a1ac"
    ):
        raise ValueError("Unexpected CPU operators after patching")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument(
        "--patches", type=Path, help="directory with the four original patches"
    )
    a = cli.parse_args()
    apply(a.source.resolve(), a.patches)
    print(
        "Verified four patches by Daniel Oliveira for Neutrino-2 by Fermion Research."
    )
