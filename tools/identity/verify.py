"""Cross-check the static index against the public tables and both local clients."""

import json
import subprocess
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from gguf_id import Catalog, load_index, origin, target_files
from reuse import FIELDS, compare

HERE = Path(__file__).parent
DATA = HERE.parents[1] / "data"


def project(table, names):
    return [[row[c] for c in names] for row in table]


def verify():
    hub = pq.read_table(DATA / "gguf_files.parquet").to_pylist()
    ollama = pq.read_table(DATA / "ollama_layers.parquet").to_pylist()
    pairs = pq.read_table(DATA / "gguf_reuse.parquet").to_pylist()
    counts, other = compare(hub)
    if pairs != other:
        raise ValueError("Shared-file table changed")
    summary = json.loads((DATA / "reuse-summary.json").read_bytes())
    if not counts.items() <= summary.items():
        raise ValueError("Wrong reuse summary")
    index = Catalog(load_index())
    found = Counter(
        (item["repo_id"], item["revision"], item["path"], sha, f["file_bytes"])
        for sha in index.files
        for f in [index.file(sha)]
        for item in f["hugging_face"]
    )
    reported = Counter(
        (r["repo_id"], r["revision"], r["path"], r["sha256"], r["file_bytes"])
        for r in hub
    )
    if reported != found:
        raise ValueError("Hub tables disagree")
    for row in ollama:
        layer = index.file(row["sha256"], row["file_bytes"])
        if (
            index.tags.get(row["tag"]) != row["manifest_sha256"]
            or len(layer["hugging_face"]) != row["hugging_face_paths"]
        ):
            raise ValueError("Layer mismatch")
    reusable = set()
    for row in pairs:
        if row["shared_bytes"] <= 0:
            continue
        for key in ["first_a", "first_b"]:
            url = origin((row["repo_id"], row["revision"]), row[key])["url"]
            reusable.add(url)
    supported = 0
    for target in reusable:
        try:
            target_files(index, target)
        except ValueError as exc:
            if "manual instructions" not in str(exc):
                raise
        else:
            supported += 1
    print(supported, "of", len(reusable), "sets with shared files support local links")
    payload = {
        "files": project(hub, ["sha256", "file_bytes", "repo_id", "revision", "path"]),
        "layers": project(
            ollama,
            [
                "tag",
                "manifest_sha256",
                "role",
                "sha256",
                "file_bytes",
                "hugging_face_paths",
            ],
        ),
        "pairs": project(pairs, FIELDS),
    }
    subprocess.run(
        ["node", HERE / "check-browser.cjs"],
        input=json.dumps(payload, ensure_ascii=True).encode(),
        check=True,
    )


if __name__ == "__main__":
    verify()
