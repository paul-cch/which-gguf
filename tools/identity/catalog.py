"""Build the offline digest index and a row per public path for the Hub dataset."""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import io
import json
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from layers import export as export_layers
from snapshot import DEFAULT, check, pair, safe

SPLIT = re.compile(r"(.*)-(\d{5})-of-(\d{5})(\.gguf)", re.IGNORECASE)
SCHEMA = pa.schema(
    [
        ("sha256", pa.string()),
        ("file_bytes", pa.int64()),
        ("repo_id", pa.string()),
        ("revision", pa.string()),
        ("path", pa.string()),
        ("part_index", pa.int32()),
        ("part_count", pa.int32()),
        ("all_parts_listed", pa.bool_()),
        ("download_rank", pa.int32()),
        ("trending_rank", pa.int32()),
        ("in_picker_revision", pa.bool_()),
    ]
)


def load(p):
    return json.loads(p.read_bytes())


def numbering(path):
    match = SPLIT.fullmatch(path)
    if not match:
        return None, None, None
    prefix, index, total, ext = match.groups()
    if not 1 <= int(index) <= int(total):
        return None, None, None
    return (prefix, total, ext), int(index), int(total)


def read(folder):
    source = load(folder / "selection.json")
    rows = []
    skipped = collections.Counter()
    for i, record in enumerate(source["sources"]):
        item = load(folder / "metadata" / f"{i:04d}.json")
        check(item["source"] == record, "Unexpected metadata order")
        repo, rev = pair(record["repo"], record["revision"])
        if "excluded" in item:
            skipped["excluded_revisions"] += 1
            continue
        files = item["files"]
        skipped["unindexed_files"] += item["skipped"]
        if not files:
            skipped["empty_revisions"] += 1
        counts = collections.Counter(numbering(name)[0] for name in files)
        for name, (size, sha) in files.items():
            check(
                safe(name)
                and re.fullmatch(r"[a-f0-9]{64}", sha)
                and 24 <= size < 2**53,
                "Unsafe metadata",
            )
            key, idx, total = numbering(name)
            rows.append(
                {
                    "sha256": sha,
                    "file_bytes": size,
                    "repo_id": repo,
                    "revision": rev,
                    "path": name,
                    "part_index": idx,
                    "part_count": total,
                    "all_parts_listed": None if key is None else counts[key] == total,
                    "download_rank": record.get("downloads"),
                    "trending_rank": record.get("trendingScore"),
                    "in_picker_revision": bool(record.get("picker")),
                }
            )
    return source, rows, dict(skipped)


def verify_picker(rows, picker):
    locations = {
        (r["repo_id"], r["revision"], r["path"]): (r["file_bytes"], r["sha256"])
        for r in rows
    }
    check(len(locations) == len(rows), "Duplicate path in revision")
    expected = {}
    for src in load(picker)["sources"]:
        for v in src["variants"]:
            for f in v["files"]:
                key = (src["repo"], src["revision"], f["path"])
                value = (f["bytes"], f["sha256"])
                check(expected.setdefault(key, value) == value, "Picker paths disagree")
    missing = 0
    for key, value in expected.items():
        if key in locations:
            check(locations[key] == value, "Picker and Hub disagree")
        else:
            missing += 1
    return {
        "paths": len(expected),
        "matched": len(expected) - missing,
        "missing": missing,
    }


def compact(rows, utc):
    refs = []
    index = {}
    by_digest = {}
    for r in rows:
        key = (r["repo_id"], r["revision"])
        if key not in index:
            index[key] = len(refs)
            refs.append(list(key))
        entry = by_digest.setdefault(r["sha256"], [r["file_bytes"], []])
        check(entry[0] == r["file_bytes"], "One digest with different lengths")
        # No model names are inferred from the bytes or user-supplied filename.
        entry[1].append([index[key], r["path"]])
    return {"version": 1, "utc": utc, "refs": refs, "digests": by_digest}


def unpack(data):
    for sha, (size, items) in data["digests"].items():
        for idx, name in items:
            yield (sha, size, *data["refs"][idx], name)


def encode(data):
    content = json.dumps(
        data, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()
    out = io.BytesIO()
    with gzip.GzipFile(fileobj=out, mode="wb", mtime=0, compresslevel=9) as f:
        f.write(content)
    return out.getvalue()


def parquet_bytes(table):
    buf = io.BytesIO()
    pq.write_table(
        table, buf, compression="zstd", compression_level=12, row_group_size=4096
    )
    result = buf.getvalue()
    check(pq.read_table(io.BytesIO(result)).equals(table), "Parquet round trip")
    return result


def write(folder, selection, rows, counts, picker, inputs):
    rows.sort(key=lambda r: (r["sha256"], r["repo_id"], r["revision"], r["path"]))
    check(rows, "Empty index")
    index = compact(rows, selection["utc"])
    refs, ollama, ollama_counts = export_layers(inputs, index["digests"])
    index["ollama"] = refs
    raw = encode(index)
    view = json.loads(gzip.decompress(raw))
    public = [
        (r["sha256"], r["file_bytes"], r["repo_id"], r["revision"], r["path"])
        for r in rows
    ]
    check(list(unpack(view)) == public, "Index round trip")
    paths = [v for _, v in view["digests"].values()]
    summary = {
        "selection_utc": selection["utc"],
        "requested_revisions": len(selection["sources"]),
        "indexed_revisions": len(view["refs"]),
        "repositories": len({k[0] for k in view["refs"]}),
        "paths": len(rows),
        "digests": len(paths),
        "repeat_digests": sum(len(v) > 1 for v in paths),
        "multi_repo_digests": sum(
            len({view["refs"][i][0].casefold() for i, _ in v}) > 1 for v in paths
        ),
        "numbered_paths": sum(r["part_count"] is not None for r in rows),
        "picker": verify_picker(rows, picker),
        "omissions": counts,
        "catalog_sha256": hashlib.sha256(raw).hexdigest(),
    }
    parquet = parquet_bytes(pa.Table.from_pylist(rows, schema=SCHEMA))
    other = parquet_bytes(ollama)
    summary["ollama"] = ollama_counts
    summary["ollama_sha256"] = hashlib.sha256(other).hexdigest()
    summary["parquet_sha256"] = hashlib.sha256(parquet).hexdigest()
    folder.mkdir()
    for filename, content in [
        ("digests.json.gz", raw),
        ("gguf_files.parquet", parquet),
        ("ollama_layers.parquet", other),
        (
            "index-summary.json",
            json.dumps(summary, sort_keys=True, indent=2).encode() + b"\n",
        ),
    ]:
        with (folder / filename).open("xb") as f:
            f.write(content)
    print(json.dumps(summary, sort_keys=True, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--picker", type=Path, default=DEFAULT)
    args = cli.parse_args()
    write(args.out, *read(args.folder), args.picker, args.folder)
