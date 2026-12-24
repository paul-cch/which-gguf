"""Find complete GGUF downloads sharing whole files across Hub repositories."""

from __future__ import annotations

import argparse
import collections
import hashlib
import itertools
import json
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

DATA = Path(__file__).resolve().parents[2] / "data"


def compare(rows):
    seen = set()
    sizes = {}
    publishers = collections.defaultdict(set)
    paths = collections.Counter()
    groups = collections.defaultdict(dict)
    for row in rows:
        repo, rev, name = row["repo_id"], row["revision"], row["path"]
        sha, size = row["sha256"], row["file_bytes"]
        if (repo, rev, name) in seen:
            raise ValueError("Duplicate Hub path")
        seen.add((repo, rev, name))
        if (
            not re.fullmatch("[a-f0-9]{64}", sha)
            or size <= 0
            or sizes.setdefault(sha, size) != size
        ):
            raise ValueError("Invalid digest or conflicting byte lengths")
        publishers[sha].add(repo)
        paths[sha] += 1
        i, n = row["part_index"], row["part_count"]
        if i is None or n < 2:
            continue
        suffix = f"-{i:05d}-of-{n:05d}"
        if (
            not 1 <= i <= n
            or not name[:-5].endswith(suffix)
            or name[-5:].lower() != ".gguf"
        ):
            raise ValueError("Invalid split name")
        key = repo, rev, name[: -5 - len(suffix)], n, name[-5:]
        groups[key][i] = name, sha, row["all_parts_listed"]

    # Invert the file index. Only pairs with at least one matching digest
    # enter the result. A missing part makes the entire set ineligible.
    by_digest = collections.defaultdict(list)
    builds = {}
    for (repo, rev, _, n, _), group in groups.items():
        complete = n == len(group)
        if any(ready != complete for _, _, ready in group.values()):
            raise ValueError("Inconsistent split completeness")
        if not complete:
            continue
        key = repo, rev, group[1][0]
        contents = {item[1] for item in group.values()}
        if len(contents) != n:
            raise ValueError("A split repeats one of its own parts")
        builds[key] = contents, sum(sizes[s] for s in contents)
        for sha in contents:
            by_digest[sha].append(key)
    matches = collections.defaultdict(list)
    for sha, candidates in by_digest.items():
        for a, b in itertools.combinations(sorted(candidates), 2):
            if a[0] != b[0]:
                matches[a, b].append(sha)

    pairs = []
    for (a, b), shared in sorted(matches.items()):
        left, size_a = builds[a]
        right, size_b = builds[b]
        if set(shared) != left & right:
            raise ValueError("Missed part in intersection")
        kept = sum(sizes[s] for s in shared)
        pairs.append(
            {
                "repo_a": a[0],
                "revision_a": a[1],
                "first_a": a[2],
                "repo_b": b[0],
                "revision_b": b[1],
                "first_b": b[2],
                "parts_a": len(left),
                "parts_b": len(right),
                "bytes_a": size_a,
                "bytes_b": size_b,
                "shared_files": len(shared),
                "shared_bytes": kept,
                "need_b_from_a": size_b - kept,
                "need_a_from_b": size_a - kept,
                "shared_sha256": sorted(shared),
            }
        )
    cross = {k for k, repos in publishers.items() if len(repos) > 1}
    across = {k for pair in matches for k in pair}
    counts = collections.Counter(k[0] for k in builds)
    summary = {
        "complete_sets": len(builds),
        "complete_repos": len(counts),
        "cross_repo_pairs": (len(builds) ** 2 - sum(n * n for n in counts.values()))
        // 2,
        "sharing_pairs": len(matches),
        "sharing_sets": len(across),
        "sharing_repos": len({k[0] for k in across}),
        "sharing_repo_pairs": len({(a[0], b[0]) for a, b in matches}),
        "identical_pairs": sum(
            r["bytes_a"] == r["bytes_b"] == r["shared_bytes"] for r in pairs
        ),
        "multi_part_overlap": sum(len(h) > 1 for h in matches.values()),
        "repeated_digests_all_paths": len(cross),
        "repeated_paths": sum(paths[k] for k in cross),
        "repeated_repos": len({name for k in cross for name in publishers[k]}),
        "shared_digests_in_pairs": len(
            {s for group in matches.values() for s in group}
        ),
        "most_listed": [
            {
                "sha256": sha,
                "file_bytes": sizes[sha],
                "paths": paths[sha],
                "repos": len(publishers[sha]),
                "sets": len(by_digest[sha]),
                "set_repos": len({k[0] for k in by_digest[sha]}),
            }
            for sha in sorted(cross, key=lambda k: (-paths[k], k))[:10]
        ],
    }
    return summary, pairs


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--out", type=Path, help="Create new files in an existing directory"
    )
    args = cli.parse_args()
    source = DATA / "gguf_files.parquet"
    summary, rows = compare(pq.read_table(source).to_pylist())
    table = pa.Table.from_pylist(rows)
    folder = args.out or DATA
    path = folder / "gguf_cross_reuse.parquet"
    stats = folder / "reuse-cross-summary.json"
    if args.out:
        if path.exists() or stats.exists():
            cli.error("Use a fresh destination")
        with path.open("xb") as f:
            pq.write_table(table, f, compression="zstd", compression_level=10)
    summary["source_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    summary["table_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    if args.out:
        with stats.open("x", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, sort_keys=True)
            f.write("\n")
    if (
        not pq.read_table(path).equals(table)
        or json.loads(stats.read_bytes()) != summary
    ):
        raise ValueError("Published data differs from the Hub index")
    print(
        summary["sharing_pairs"],
        "matches among",
        summary["cross_repo_pairs"],
        "cross-repository pairs",
    )


if __name__ == "__main__":
    main()
