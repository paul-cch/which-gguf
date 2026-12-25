"""Recheck GGUF paths, revisions, sizes and whole-file digests using public metadata."""

from __future__ import annotations

import json
from pathlib import Path

if __package__:
    from . import gguf_reuse as gg
else:
    import gguf_reuse as gg


def expected(data, proof):
    """Include the older DeepSeek files used as counterexamples."""
    refs = {}

    def add(source, path, length, digest):
        key = (source["repo"], source["revision"])
        rows = refs.setdefault(key, {})
        pair = length, digest
        if rows.setdefault(path, pair) != pair:
            raise ValueError(f"Conflicting entries for {key} {path}")

    files = {f["id"]: f for f in data["files"]}
    for f in files.values():
        digest = f["sha256"]
        add(f, f["path"], data["records"][digest]["size"], digest)
    for build in data["builds"]:
        src = files[build["table"]]
        for part in build["files"]:
            add(src, part["path"], part["bytes"], part["sha256"])
    for f in proof["negative_examples"]:
        add(f, f["path"], f["size"], f["file"])
    return refs


def check(api, refs):
    count = 0
    for (repo, rev), files in sorted(refs.items()):
        info = api.model_info(
            repo, revision=rev, files_metadata=True, token=False, timeout=30
        )
        if info.sha != rev or info.id != repo or info.private or info.gated:
            raise ValueError(f"Check access or revision for {repo}")
        listing = {p.rfilename: p for p in info.siblings}
        for path, (size, digest) in files.items():
            f = listing.get(path)
            if (
                not f
                or not f.lfs
                or f.size != size
                or f.lfs.size != size
                or f.lfs.sha256 != digest
            ):
                raise ValueError(f"Check {repo}@{rev}/{path}")
            count += 1
        print(repo, rev, len(files))
    return count


def main():
    from huggingface_hub import HfApi

    data, _ = gg.load()
    path = Path(__file__).resolve().parents[2] / "data/gguf-table-proof.json"
    refs = expected(data, json.loads(path.read_bytes()))
    api = HfApi(endpoint="https://huggingface.co", token=False)
    count = check(api, refs)
    print(f"Verified metadata for {count} paths at {len(refs)} pinned revisions.")


if __name__ == "__main__":
    main()
