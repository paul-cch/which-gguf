"""Identify NextN declarations and tensors across the pinned, weight-free GGUF snapshot."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import which_gguf_device as device  # noqa: E402 - use the planner from this checkout.

WORK = Path(os.environ.get("WORKDIR", ROOT / ".work")).resolve()
BIN = WORK / "spec"
FIELDS = (
    "block_count",
    "nextn_layers",
    "block_tensors",
    "block_bytes",
    "has_trunk",
    "projection",
    "embedding_norm",
    "hidden_norm",
    "own_embedding",
    "own_output_norm",
    "own_output",
    "other_projection",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def snapshot():
    raw = device.verify((ROOT / "data" / device.PACK).read_bytes())
    # The archive has a pinned digest. Read bounded members by content digest
    # and keep file names from the archive out of filesystem operations.
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:xz") as pack:
        first = pack.next()
        require(first and first.name == "manifest.json" and first.isfile(), "Manifest")
        manifest = json.load(pack.extractfile(first))
        index = json.loads((ROOT / "docs/catalog.json").read_bytes())
        require(
            all(index[k] == manifest[k] for k in ("snapshot", "llama_cpp")),
            "Snapshot mismatch",
        )
        builds = manifest["builds"]
        require(len(builds) == index["counts"]["builds"], "Incomplete index")
        lookup = {
            (s["repo"], s["revision"], b["quant"]): b
            for s in index["sources"]
            for b in s["variants"]
        }
        seen = set()
        for b in builds:
            key = identity(b)
            ref = lookup[key]
            require(
                key not in seen
                and b["layers"] == ref["layers"]
                and b["architecture"] == ref["architecture"]
                and b["limit"] == ref["context_limit"],
                "Unpaired build",
            )
            require(
                [{k: f[k] for k in ("path", "bytes", "sha256")} for f in b["parts"]]
                == ref["files"],
                "Changed files",
            )
            seen.add(key)
        needed = {p["template"] for b in builds for p in b["parts"]}
        data = {}
        for member in pack:
            key = member.name.removeprefix("templates/")
            if key not in needed:
                continue
            require(
                key not in data
                and member.isfile()
                and 24 <= member.size <= 4 * device.MIB,
                "Member",
            )
            value = pack.extractfile(member).read()
            require(
                hashlib.sha256(value).hexdigest() == key and value[:4] == b"GGUF",
                "Template digest",
            )
            data[key] = value
        require(set(data) == needed, "Missing templates")
    return builds, data


def identity(b):
    return b["repo"], b["revision"], b["quant"]


def scan(builds, data):
    with tempfile.TemporaryDirectory(dir=BIN) as folder:
        paths = {}
        for i, (key, header) in enumerate(data.items()):
            dst = Path(folder) / str(i)
            dst.write_bytes(header)
            paths[key] = dst
        reports = {}
        for b in builds:
            key = tuple(p["template"] for p in b["parts"])
            if key not in reports:
                p = subprocess.run(
                    [BIN / "scan", *(paths[k] for k in key)],
                    check=True,
                    capture_output=True,
                    timeout=30,
                    text=True,
                )
                marker, status, *values = p.stdout.split()
                require(
                    marker == "nextn" and len(values) == len(FIELDS), "Scanner output"
                )
                reports[key] = {
                    "status": status,
                    **dict(zip(FIELDS, map(int, values), strict=True)),
                }
            row = reports[key]
            if row["nextn_layers"]:
                require(
                    row["block_count"] - row["nextn_layers"] == b["layers"],
                    "Layer number mismatch",
                )
            yield {
                "repo_id": b["repo"],
                "revision": b["revision"],
                "quant": b["quant"],
                "architecture": b["architecture"],
                "layers": b["layers"],
                "parts": len(key),
                "file_bytes": sum(p["bytes"] for p in b["parts"]),
                "first_file": b["parts"][0]["path"],
                **row,
            }


def write(rows, target):
    out = target.with_suffix(".partial")
    with out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    out.replace(target)


def main():
    rows = list(scan(*snapshot()))
    write(rows, BIN / "inventory.csv")
    print(Counter(r["status"] for r in rows))
    print(Counter(r["architecture"] for r in rows if r["status"] == "embedded"))


if __name__ == "__main__":
    main()
