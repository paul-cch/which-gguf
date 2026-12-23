"""Measure identical whole files across numbered sets in a single Hub revision."""

from __future__ import annotations

import argparse
import collections
import hashlib
import itertools
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

FIELDS = (
    "repo_id",
    "revision",
    "first_a",
    "first_b",
    "parts_a",
    "parts_b",
    "bytes_a",
    "bytes_b",
    "shared_files",
    "shared_bytes",
    "need_b_from_a",
    "need_a_from_b",
)
SCHEMA = pa.schema(
    [(k, pa.string() if k in FIELDS[:4] else pa.int64()) for k in FIELDS]
)


def compare(rows):
    groups = collections.defaultdict(lambda: collections.defaultdict(dict))
    sha_size = {}
    seen = set()
    for r in rows:
        i = r["part_index"]
        n = r["part_count"]
        if i is None or n < 2:
            continue
        repo, rev, name = r["repo_id"], r["revision"], r["path"]
        ending = f"-{i:05d}-of-{n:05d}"
        if not (
            1 <= i <= n and name[:-5].endswith(ending) and name[-5:].lower() == ".gguf"
        ):
            raise ValueError("Invalid numbering")
        prefix = name[: -5 - len(ending)]
        sha, size = r["sha256"], r["file_bytes"]
        if sha_size.setdefault(sha, size) != size:
            raise ValueError("One digest with different lengths")
        if (repo, rev, name) in seen:
            raise ValueError("Duplicate path")
        seen.add((repo, rev, name))
        groups[repo, rev][prefix, n, name[-5:]][i] = (name, sha, r["all_parts_listed"])
    pairs = []
    summary = collections.Counter()
    for (repo, revision), variants in sorted(groups.items()):
        complete = {}
        for (_, n, _), parts in variants.items():
            ready = len(parts) == n
            if any(row[2] != ready for row in parts.values()):
                raise ValueError("Inconsistent part availability flag")
            if not ready:
                summary["incomplete_sets"] += 1
                continue
            hashes = frozenset(r[1] for r in parts.values())
            if len(hashes) != n:
                raise ValueError("Duplicate contents within one set")
            complete[parts[1][0]] = hashes
        summary["complete_sets"] += len(complete)
        if len(complete) < 2:
            continue
        summary["compared_repositories"] += 1
        summary["compared_sets"] += len(complete)
        for (first_a, a), (first_b, b) in itertools.combinations(
            sorted(complete.items()), 2
        ):
            intersection = a & b
            left = sum(sha_size[h] for h in a)
            right = sum(sha_size[h] for h in b)
            shared = sum(sha_size[h] for h in intersection)
            pairs.append(
                dict(
                    zip(
                        FIELDS,
                        (
                            repo,
                            revision,
                            first_a,
                            first_b,
                            len(a),
                            len(b),
                            left,
                            right,
                            len(intersection),
                            shared,
                            right - shared,
                            left - shared,
                        ),
                    )
                )
            )
    summary["pairs"] = len(pairs)
    summary["sharing_pairs"] = sum(p["shared_files"] > 0 for p in pairs)
    summary["sharing_repositories"] = len(
        {p["repo_id"] for p in pairs if p["shared_files"]}
    )
    summary["identical_pairs"] = sum(
        p["bytes_a"] == p["bytes_b"] == p["shared_bytes"] for p in pairs
    )
    summary["largest_overlap_bytes"] = max(
        (p["shared_bytes"] for p in pairs), default=0
    )
    return dict(summary), pairs


def save(folder):
    source = folder / "gguf_files.parquet"
    summary, pairs = compare(pq.read_table(source).to_pylist())
    target = folder / "gguf_reuse.parquet"
    table = pa.Table.from_pylist(pairs, schema=SCHEMA)
    with target.open("xb") as f:
        pq.write_table(
            table, f, compression="zstd", compression_level=12, row_group_size=4096
        )
    if pq.read_table(target) != table:
        raise ValueError("Table round trip failed")
    summary.update(
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        table_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
    )
    with (folder / "reuse-summary.json").open("x") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
        f.write("\n")
    print(summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "folder", type=Path, help="Directory containing gguf_files.parquet"
    )
    save(cli.parse_args().folder)
