"""Fetch the pinned compressed inputs for Pack of Pups. Do not fetch or import model code."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
from pathlib import Path
from urllib.parse import quote

import requests
from weights import (
    MANIFEST,
    MATRICES,
    REPO,
    REV,
    SOURCE,
    WORK,
    names,
    require,
    sources,
    verify,
)

FILES = {
    "LICENSE": 11544,
    "chat_template.jinja": 11858,
    "config.json": 3831,
    "embeddings.safetensors": 1033011616,
    "generation_config.json": 201,
    "pack.json": 229870,
    "shared.safetensors": 1806824480,
    "small.safetensors": 58710536,
    "tokenizer.json": 13305274,
    "tokenizer_config.json": 8645,
}
for i in range(4):
    experts, scales = names(i)
    FILES[experts], FILES[scales] = 1673559088, 503327032


def fetch(root, path, size, signature, download):
    require(not path.is_symlink(), "Refusing a symbolic link")
    if path.exists():
        require(path.stat().st_size == size, f"Size mismatch for {path.name}")
        verify(path, signature)
        return
    require(
        download, f"Missing {path.name}. Use --download to retrieve the pinned inputs."
    )
    tmp = path.with_suffix(path.suffix + ".partial")
    require(not tmp.is_symlink(), "Refusing a symbolic link")
    start = tmp.stat().st_size if tmp.exists() else 0
    require(0 <= start <= size, f"Oversized partial file {path.name}")
    require(
        shutil.disk_usage(path.parent).free > size - start + 2**30,
        "Low free disk space",
    )
    if start < size:
        headers = {"Accept-Encoding": "identity"}
        if start:
            headers["Range"] = f"bytes={start}-"
        url = "https://huggingface.co/" + quote(root)
        with requests.get(
            url, headers=headers, stream=True, timeout=(15, 120)
        ) as response:
            require(
                response.status_code == (206 if start else 200),
                f"HTTP {response.status_code} for {path.name}",
            )
            if start:
                require(
                    response.headers.get("Content-Range")
                    == f"bytes {start}-{size - 1}/{size}",
                    "Unexpected range",
                )
            with tmp.open("ab" if tmp.exists() else "xb") as stream:
                require(stream.tell() == start, "Changed partial file")
                for block in response.iter_content(2**20):
                    require(stream.tell() + len(block) <= size, "Unexpected input size")
                    stream.write(block)
                stream.flush()
                os.fsync(stream.fileno())
    require(tmp.stat().st_size == size, f"Short transfer for {path.name}")
    verify(tmp, signature)
    require(not path.exists() and not path.is_symlink(), "Destination changed")
    tmp.rename(path)


def run(download):
    base = f"{REPO}/resolve/{REV}/"
    fetch(base + "SHA256SUMS", SOURCE / "SHA256SUMS", 12384, MANIFEST, download)
    pins = sources()
    for name, size in FILES.items():
        fetch(base + name, SOURCE / name, size, pins[name], download)
        print("Verified", name, size, flush=True)
    metadata = json.loads(Path(__file__).with_name("imatrices.json").read_bytes())
    require(set(metadata) == set(MATRICES), "Expected both importance matrices")
    for author, sha in MATRICES.items():
        entry = metadata[author]
        require(
            entry["repo"] == f"{author}/Qwen4-35B-A3B-GGUF" and entry["sha256"] == sha,
            "Unexpected importance matrix",
        )
        url = f"{entry['repo']}/resolve/{entry['revision']}/{entry['name']}"
        fetch(url, WORK / (author + ".gguf"), entry["bytes"], sha, download)
        print("Verified", author, entry["bytes"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--download",
        action="store_true",
        help="Download missing files. Otherwise verify local inputs.",
    )
    args = cli.parse_args()
    os.umask(0o077)
    SOURCE.mkdir(parents=True, exist_ok=True)
    require(
        not SOURCE.is_symlink() and not WORK.is_symlink(),
        "Use a private working directory",
    )
    with (WORK / "fetch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.download)
