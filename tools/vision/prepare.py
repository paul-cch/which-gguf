"""Verify the official inputs and prepare sparse Qwen4 text headers for the vision experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import requests
from evaluate import ARCHIVE, HERE, RELEASE, ROOT, digest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import collect

REPO = "unsloth/Qwen4-35B-A3B-GGUF"
REV = "3260a77d6f04ad2a5b227b1915b6a1d148140fad"
HEADERS = (
    "b6bf8b4290f9d9dc7cfb120349aea34d7b10e136def849cd04461dbb7c0b8c64",
    "32f2c96b5a92756a497112459f901baf16d8f3d27729c412b6cbd9b8dfd114ad",
)
FILES = {
    "qwen.gguf": (
        f"https://huggingface.co/{REPO}/resolve/{REV}/mmproj-BF16.gguf",
        "db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e",
        902822144,
    ),
    "qwen8.gguf": (
        "https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/3491e7cd686ae33d406931faf76db98fc6cb9c06/mmproj-Qwen4-35B-A3B-Q8_0.gguf",
        "a9a7a9f782a7865bf7df063814d0c7914d4c726979c397f9bcad7bd8a79cc491",
        614194208,
    ),
    "samples.tar.gz": (RELEASE, ARCHIVE, 32 * 2**20),
}


def fetch(path, url, sha, limit, download):
    if not path.exists():
        if not download:
            raise FileNotFoundError(
                f"{path.name} missing. Pass --download to retrieve public inputs."
            )
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            partial = Path(tmp) / path.name
            with (
                requests.get(url, stream=True, timeout=(15, 120)) as r,
                partial.open("xb") as f,
            ):
                r.raise_for_status()
                for block in r.iter_content(2**20):
                    if len(block) + f.tell() > limit:
                        raise ValueError(f"{path.name} exceeded size limit")
                    f.write(block)
            if digest(partial) != sha:
                raise ValueError(f"Unexpected download for {path.name}")
            partial.replace(path)
    if path.is_symlink() or digest(path) != sha:
        raise ValueError(f"Unexpected input for {path.name}")
    print("Verified", path.name)


def prepare_headers(download):
    sources = json.loads((ROOT / "docs" / "catalog.json").read_text())["sources"]
    source = next(s for s in sources if s["repo"] == REPO and s["revision"] == REV)
    variant = next(b for b in source["variants"] if b["quant"] == "UD-Q4_K_M")
    (collect.WORK / "headers").mkdir(exist_ok=True)
    for part, sha in zip(variant["files"], HEADERS, strict=True):
        prefix = collect.WORK / "headers" / part["sha256"]
        if not prefix.exists():
            if not download:
                raise FileNotFoundError(
                    "Pass --download to retrieve the two text headers"
                )
            prefix = collect.fetch_header(source, part)
        if digest(prefix) != sha:
            raise ValueError("Unexpected text header")
    # Keep sparse placeholders inside a dedicated directory, away from real model files.
    dest = HERE / "headers-only"
    dest.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        probe = Path(tmp) / "probe"
        with probe.open("wb") as stream:
            stream.truncate(16 * 2**20)
        if probe.stat().st_blocks * 512 > 1024**2:
            raise OSError("The scratch directory needs sparse-file support")
        for part, sha in zip(variant["files"], HEADERS, strict=True):
            prefix = collect.WORK / "headers" / part["sha256"]
            file = dest / Path(part["path"]).name
            if not file.exists():
                temp = Path(tmp) / file.name
                shutil.copyfile(prefix, temp)
                with temp.open("r+b") as output:
                    output.truncate(part["bytes"])
                temp.rename(file)
            if (
                file.is_symlink()
                or file.stat().st_size != part["bytes"]
                or file.stat().st_blocks * 512 > 34 * 2**20
            ):
                raise ValueError(f"Unexpected file in {dest}")
            with file.open("rb") as f:
                if hashlib.sha256(f.read(prefix.stat().st_size)).hexdigest() != sha:
                    raise ValueError("Sparse header changed")
    print("Verified two text headers and their logical sizes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download up to 1.6 GiB of public inputs",
    )
    parser.add_argument(
        "--source-only",
        action="store_true",
        help="Prepare just the BF16 conversion input",
    )
    args = parser.parse_args()
    os.umask(0o077)
    HERE.mkdir(parents=True, exist_ok=True)
    for name, metadata in FILES.items():
        if args.source_only and name != "qwen.gguf":
            continue
        fetch(HERE / name, *metadata, args.download)
    if not args.source_only:
        prepare_headers(args.download)


if __name__ == "__main__":
    main()
