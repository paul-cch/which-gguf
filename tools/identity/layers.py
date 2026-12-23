"""Verify the frozen public manifests and map their IDs to model layer digests."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
from ollama_tags import extract
from snapshot import check

SCHEMA = pa.schema(
    [
        ("tag", pa.string()),
        ("manifest_sha256", pa.string()),
        ("role", pa.string()),
        ("sha256", pa.string()),
        ("file_bytes", pa.int64()),
        ("checked_utc", pa.string()),
        ("hugging_face_paths", pa.int32()),
    ]
)


def load(path: Path):
    return json.loads(path.read_bytes())


def export(folder, hub):
    index = load(folder / "ollama-index.json")
    requests = load(folder / "ollama-sources.json")
    desired = [
        f"{name}:{tag}" for name, tags in requests["families"].items() for tag in tags
    ]
    check(
        index["selection_utc"] == requests["utc"] and len(set(desired)) == len(desired),
        "Ambiguous tag selection",
    )
    known = {d["tag"]: d for d in index["manifests"]}
    check(
        set(desired) == set(known).union(index["omitted"])
        and not set(known).intersection(index["omitted"]),
        "Unaccounted registry tags",
    )
    unique = set()
    cross = set()
    compressed = []
    rows = []
    for tag in desired:
        if tag not in known:
            continue
        row = known[tag]
        raw = (folder / "manifests" / (tag.replace(":", "@") + ".json")).read_bytes()
        record = extract(tag, raw)
        check(
            record and {**record, "checked_utc": row["checked_utc"]} == row,
            "Changed registry layer",
        )
        compressed.append([tag, record["manifest_sha256"], record["layers"]])
        for kind, sha, length in record["layers"]:
            n = 0
            if sha in hub:
                size, found = hub[sha]
                check(size == length, "Inconsistent size for matching layer")
                n = len(found)
                cross.add(sha)
            unique.add(sha)
            rows.append(
                {
                    "tag": tag,
                    "manifest_sha256": record["manifest_sha256"],
                    "role": kind,
                    "sha256": sha,
                    "file_bytes": length,
                    "checked_utc": row["checked_utc"],
                    "hugging_face_paths": n,
                }
            )
    check(len(known) == len(index["manifests"]) == len(compressed), "Duplicate tag")
    summary = {
        "requested_tags": len(desired),
        "tags": len(known),
        "omitted_tags": len(index["omitted"]),
        "layer_records": len(rows),
        "distinct_layers": len(unique),
        "also_on_hub": len(cross),
    }
    return compressed, pa.Table.from_pylist(rows, schema=SCHEMA), summary
