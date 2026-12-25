"""Reconstruct the Qwen4 choices that changed, using only two published reports."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "data"
PAGE = ROOT / "docs/kv-choices/batch"
BASE = "0fc5a157c4983865f92c119c5f13ada35e3f55659c461d2e1714232a5419b79a"
FOLLOW = "628dced81c82706b53131332c531277346290705837233e32cc9d5afc11348db"
CACHE = ("f16", "q8_0", "q4_0")
PAIRS = ((0, 2), (0, 1), (1, 2))
NAMES = ("q4_vs_f16", "q8_vs_f16", "q4_vs_q8")
LAYOUTS = ("batched", "serial")
COLUMNS = tuple(f"{layout}_{kv}_correct" for layout in LAYOUTS for kv in CACHE)
SHIFTS = ("both_gained", "both_lost", "opposite", "batched_only", "serial_only")
TOTAL = 1267


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_reports():
    original = DATA / "winogrande-cache.json"
    follow = DATA / "winogrande-batching.json"
    require(
        digest(original) == BASE and digest(follow) == FOLLOW,
        "Unexpected report digest",
    )
    a, b = [json.loads(p.read_bytes()) for p in (original, follow)]
    require(a["threads"] == 4 and b["baseline_sha256"] == BASE, "Wrong baseline")
    require(b["runner_sha256"] == digest(HERE / "batching.py"), "Check the protocol")
    require(a["binary_sha256"] == b["binary_sha256"], "Scorer changed")
    for run in (a, b):
        require(len(run["results"]) == 19 and not run["omitted"], "Missing a run")
        require(
            all(r["exit"] == 0 and r["status"] == "ok" for r in run["results"]),
            "Failed pass",
        )
    for name, items in (("repeat_serial", 24), ("repeat_batched", 212)):
        test = b[name]
        require(
            test["items"] == test["identical_margins"] == items
            and test["changed"] == test["max_abs_margin_change"] == 0,
            "Check the repeated F16 measurements",
        )
    return a, b


def shift(before, after):
    """Classify a change of cache in two layouts, with gain +1 and loss -1."""
    if not before:
        return "serial_only" if after else "neither"
    if not after:
        return "batched_only"
    if before != after:
        return "opposite"
    return "both_gained" if before == 1 else "both_lost"


def reconstruct(base, group, ids):
    """Solve nine paired differences for the six binary outcomes on each item."""
    ids = set(ids)
    totals, edges = {}, {}

    def add(a, b, result):
        gained, lost = (set(result[k]) for k in ("gained", "lost"))
        require(
            result["items"] == len(ids) and not result["ties"],
            "Unexpected count or tie",
        )
        require(
            not gained & lost
            and gained | lost <= ids
            and result["changed"] == len(gained) + len(lost)
            and all(result[k] == sorted(set(result[k])) for k in ("gained", "lost")),
            "Invalid changed rows",
        )
        for field, column in (("reference_correct", a), ("correct", b)):
            n = result[field]
            require(
                0 <= n <= len(ids) and totals.setdefault(column, n) == n,
                "Contradictory total",
            )
        require(
            totals[b] - totals[a] == len(gained) - len(lost),
            "Unbalanced gains and losses",
        )
        edges[a, b] = {i: 1 for i in gained} | {i: -1 for i in lost}

    for i, t in enumerate(group["across_layouts"]):
        require(t["cache"] == CACHE[i], "Wrong layout pair")
        add(i, i + 3, t)
    for (a, b), t in zip(PAIRS, group["within_layouts"], strict=True):
        require(
            (t["reference"], t["cache"]) == (CACHE[a], CACHE[b]), "Wrong cache pair"
        )
        (original,) = (
            r for r in base if (r["cache"], r["reference"]) == (CACHE[b], CACHE[a])
        )
        require(
            all(
                t["batched"][k] == original[k]
                for k in ("correct", "items", "gained", "lost", "ties", "changed")
            ),
            "Original choices changed",
        )
        add(a, b, t["batched"])
        add(a + 3, b + 3, t["serial"])
    require(
        len(edges) == 9 and base[0]["correct"] == totals[0],
        "Incomplete set of comparisons",
    )
    # Only the two constant patterns have the same differences.
    possibilities = {}
    for pattern in itertools.product((0, 1), repeat=6):
        differences = tuple(pattern[b] - pattern[a] for a, b in edges)
        possibilities.setdefault(differences, []).append(pattern)
    outcomes = {}
    for i in sorted(ids):
        values = tuple(e.get(i, 0) for e in edges.values())
        candidates = possibilities.get(values, [])
        require(
            len(candidates) == (1 if any(values) else 2),
            "Impossible combination of changes",
        )
        outcomes[i] = candidates[0] if any(values) else None
    known = [row for row in outcomes.values() if row is not None]
    balance = {totals[j] - sum(r[j] for r in known) for j in range(6)}
    require(
        len(balance) == 1 and 0 <= next(iter(balance)) <= len(ids) - len(known),
        "Wrong totals for unchanged items",
    )
    for (a, b), t in zip(PAIRS, group["within_layouts"], strict=True):
        changes = {k: [] for k in SHIFTS}
        for i, r in outcomes.items():
            if r is not None:
                how = shift(r[b] - r[a], r[b + 3] - r[a + 3])
                if how in changes:
                    changes[how].append(i)
        require(t["overlap"] == changes, "Overlap with serial measurements changed")
    return outcomes, [totals[i] for i in range(6)]


def rows_for(a, b):
    outcomes, totals = reconstruct(a["overall"], b["overall"], range(TOTAL))
    groups = []
    for i, (orig, extra) in enumerate(zip(a["blocks"], b["groups"], strict=True)):
        local, counts = reconstruct(orig, extra, range(i, TOTAL, 6))
        require(all(outcomes[k] == row for k, row in local.items()), "Group mismatch")
        groups.append(counts)
    require(
        len(groups) == 6 and list(map(sum, zip(*groups))) == totals, "Incomplete groups"
    )
    rows = []
    for i, pattern in outcomes.items():
        row = {"row_id": i, "group_id": i % 6, "changed_any": pattern is not None}
        row.update(
            zip(
                COLUMNS,
                map(bool, pattern) if pattern is not None else [None] * 6,
                strict=True,
            )
        )
        values = pattern or [0] * 6
        for name, (x, y) in zip(NAMES, PAIRS, strict=True):
            row[name] = shift(values[y] - values[x], values[y + 3] - values[x + 3])
        rows.append(row)
    data = {
        "size": len(rows),
        "correct": totals,
        "groups": groups,
        "input": a["input_sha256"],
        "changed": [[i, *r] for i, r in outcomes.items() if r is not None],
    }
    return data, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    data, rows = rows_for(*read_reports())
    buf = io.StringIO()
    out = csv.DictWriter(buf, list(rows[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
    text = (
        "const BatchData = "
        + json.dumps(data, separators=(",", ":"), sort_keys=True)
        + ";\n"
    )
    for path, body in [
        (PAGE / "data.js", text),
        (PAGE / "choices.csv", buf.getvalue()),
    ]:
        if args.write:
            path.write_bytes(body.encode())
        require(path.read_bytes() == body.encode(), f"Stale {path.name}")
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.Table.from_pylist(rows)
    path = DATA / "qwen4_batching.parquet"
    if args.write:
        pq.write_table(table, path, compression="zstd")
    require(table.equals(pq.read_table(path)), "Stale Parquet table")
    print(
        f"{len(data['changed'])} questions changed across six settings out of {len(rows)}"
    )


if __name__ == "__main__":
    main()
