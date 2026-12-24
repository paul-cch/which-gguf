"""Cross-check the static index against the public tables and both local clients."""

import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from cross import compare as compare_across
from gguf_id import Catalog, load_index, origin
from reuse import FIELDS, compare

HERE = Path(__file__).parent
DATA = HERE.parents[1] / "data"


def project(table, names):
    return [[row[c] for c in names] for row in table]


def verify_alternatives(index, hub, pairs, cross):
    """Reconstruct every directed hit from both tables, including the zero-hit sets."""
    expected = defaultdict(dict)
    for row in hub:
        if (
            row["part_index"] == 1
            and row["part_count"] >= 2
            and row["all_parts_listed"]
        ):
            key = origin((row["repo_id"], row["revision"]), row["path"])["url"]
            expected[key] = {}
    for pair in pairs + cross:
        if not pair["shared_bytes"]:
            continue
        urls = [
            origin(
                (
                    pair.get("repo_id") or pair["repo_" + side],
                    pair.get("revision") or pair["revision_" + side],
                ),
                pair["first_" + side],
            )["url"]
            for side in "ab"
        ]
        for i, need in enumerate(["need_b_from_a", "need_a_from_b"]):
            expected[urls[i]][urls[1 - i]] = (
                pair["shared_files"],
                pair["shared_bytes"],
                pair[need],
            )
    for url, hits in expected.items():
        report = index.alternatives(url)
        actual = {
            g["first_url"]: (len(g["matched"]), g["reuse_bytes"], g["missing_bytes"])
            for g in report["targets"]
        }
        needs = [g["missing_bytes"] for g in report["targets"]]
        if actual != hits or len(needs) != len(actual) or needs != sorted(needs):
            raise ValueError(f"Incorrect list of alternatives for {url}")
    print(
        len(expected),
        "complete downloads,",
        sum(map(len, expected.values())),
        "directed hits",
    )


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
    cross = pq.read_table(DATA / "gguf_cross_reuse.parquet").to_pylist()
    stats, matches = compare_across(hub)
    saved = json.loads((DATA / "reuse-cross-summary.json").read_bytes())
    if matches != cross or not stats.items() <= saved.items():
        raise ValueError("Wrong cross-repository matches")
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
    verify_alternatives(index, hub, pairs, cross)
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
        "cross": cross,
        "stats": stats,
    }
    subprocess.run(
        ["node", HERE / "check-browser.cjs"],
        input=json.dumps(payload, ensure_ascii=True).encode(),
        check=True,
    )


if __name__ == "__main__":
    verify()
