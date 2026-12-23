"""Select the paired GGUF files and verify every public input for the cache study."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import zipfile
from pathlib import Path
from urllib.parse import quote

import requests

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(os.environ.get("WORKDIR", ROOT / ".work")).resolve()
STUDY = WORK / "cache-study"
INDEX = json.loads((ROOT / "docs/catalog.json").read_text())
HUB = "https://huggingface.co/"
TEST_URL = HUB + "datasets/ggml-org/ci/resolve/927b3642933080f1b0e811e2f916e14c292992f9/wikitext-2-raw-v1.zip"
CORPUS = STUDY / "wiki.test.raw"
CORPUS_SHA = "173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08"
ZIP_SHA = "ef7edb566e3e2b2d31b29c1fdb0c89a4cc683597484c3dc2517919c615435a11"
BASE = "Q4_K_M"
SMALL = "Q3_K_M"
QUANTS = (BASE, SMALL)


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pairs():
    eligible = []
    for source in INDEX["sources"]:
        builds = {b["quant"]: b for b in source["variants"] if b["quant"] in QUANTS}
        if len(builds) != 2:
            continue
        if not all(b["parameters"] <= 10**9 and b["context_limit"] >= 8192 for b in builds.values()):
            continue
        if any(len(b["files"]) != 1 for b in builds.values()):
            raise ValueError("This snapshot uses single-file pairs")
        eligible.append((source, builds))
    return sorted(eligible, key=lambda pair: pair[1][BASE]["parameters"])


def fetch(url, target, size, sha):
    if target.is_file():
        if target.stat().st_size != size or digest(target) != sha:
            raise ValueError(f"Existing input does not match the snapshot: {target.name}")
        return target
    tmp = target.with_suffix(".partial")
    with requests.get(url, stream=True, timeout=(20, 90)) as response:
        if response.status_code != 200:
            raise ValueError(f"Public input unavailable. HTTP {response.status_code}")
        with tmp.open("wb") as stream:
            for chunk in response.iter_content(2**20):
                if stream.tell() + len(chunk) > size:
                    raise ValueError("Unexpected input size")
                stream.write(chunk)
    if tmp.stat().st_size != size or digest(tmp) != sha:
        raise ValueError("Input checksum mismatch")
    tmp.replace(target)
    return target


def weight(source, build, download=False):
    f, = build["files"]
    repo, rev = source["repo"], source["revision"]
    path = STUDY / "models" / (f["sha256"] + ".gguf")
    cached = WORK / "llama-cache" / ("models--" + repo.replace("/", "--")) / "snapshots" / rev / f["path"]
    if cached.is_file():
        path = cached
    if not download and not path.is_file():
        raise FileNotFoundError(f"Missing {repo} {build['quant']}. See inputs.py --help.")
    return fetch(f"{HUB}{repo}/resolve/{rev}/{quote(f['path'])}", path, f["bytes"], f["sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch missing weights and test data, up to 4.6 GiB")
    args = parser.parse_args()
    os.umask(0o077)
    (STUDY / "models").mkdir(parents=True, exist_ok=True)
    if args.download and not CORPUS.is_file():
        path = fetch(TEST_URL, STUDY / "wikitext-2-raw-v1.zip", 4721645, ZIP_SHA)
        with zipfile.ZipFile(io.BytesIO(path.read_bytes())) as files:
            text = files.read("wikitext-2-raw/wiki.test.raw")
        if hashlib.sha256(text).hexdigest() != CORPUS_SHA:
            raise ValueError("Unexpected WikiText-2 test data")
        CORPUS.write_bytes(text)
    if digest(CORPUS) != CORPUS_SHA:
        raise ValueError("Unexpected test data")
    print("Verified WikiText-2 raw test set", flush=True)
    for source, builds in pairs():
        for q in QUANTS:
            f = weight(source, builds[q], args.download)
            print(source["repo"], q, f.stat().st_size, "bytes verified", flush=True)


if __name__ == "__main__":
    main()
