"""Find separate MTP files in the exact repository revision of each plain model."""

from __future__ import annotations

import csv
import json
import re
import sys

from snapshot import BIN, ROOT, WORK, require, write

sys.path.insert(0, str(ROOT / "tools"))
from collect import MIB, fetch_header, manifest, safe_path
from templates import template

TABLE = BIN / "drafts.csv"
SHAPES = BIN / "draft-templates"


def candidates():
    with (BIN / "inventory.csv").open() as f:
        plain = {r["repo_id"] for r in csv.DictReader(f) if r["status"] == "none"}
    index = json.loads((ROOT / "docs/catalog.json").read_bytes())
    for source in index["sources"]:
        repo = source["repo"]
        if repo not in plain:
            continue
        grouped = {}
        for file in manifest(source):
            name = file["rfilename"]
            if not re.search(r"(?:^|/)mtp-[^/]+\.gguf$", name, flags=re.IGNORECASE):
                continue
            sha = file.get("lfs", {}).get("sha256", "")
            size = file["size"]
            require(
                safe_path(name)
                and re.fullmatch("[a-f0-9]{64}", sha)
                and 0 < size < 2**40
                and file["lfs"]["size"] == size,
                "Invalid draft path, size or digest",
            )
            part = grouped.setdefault(sha, {"bytes": size, "sha256": sha, "names": []})
            require(part["bytes"] == size, "Inconsistent alias")
            part["names"].append(name)
        for part in sorted(grouped.values(), key=lambda p: p["bytes"]):
            # Prefer the explicit format name in MTP/ when there is an alias.
            name, *aliases = sorted(part.pop("names"), key=lambda s: (-len(s), s))
            yield source, {"path": name, **part, "aliases": "|".join(aliases)}


def main():
    SHAPES.mkdir(exist_ok=True, mode=0o700)
    for name in ("headers", "inventory"):
        (WORK / name).mkdir(exist_ok=True, mode=0o700)
    files = list(candidates())
    require(len(files) == 77, "Expected 77 distinct same-repository drafts")
    rows = []
    for i, (src, part) in enumerate(files, 1):
        print(i, "of", len(files), src["repo"], part["path"], flush=True)
        header = fetch_header(src, part, max_prefix=20 * MIB, read_timeout=95)
        _, meta = template(part, SHAPES)
        rows.append(
            {
                "repo_id": src["repo"],
                "revision": src["revision"],
                **part,
                "original_header_bytes": header.stat().st_size,
                **meta,
            }
        )
    write(rows, TABLE)


if __name__ == "__main__":
    main()
