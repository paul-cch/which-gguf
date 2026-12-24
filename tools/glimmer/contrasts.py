"""Reproduce the 15 paired comparisons using only published flags."""

from __future__ import annotations

import argparse
import csv
import io
import itertools
import json
from pathlib import Path

if __package__:
    from . import summary
else:
    import summary

ORDER = ("compact", "wide", "int4", "q4", "q8", "bf16")
OUTPUT = summary.DATA / "glimmer-pairs.csv"


def describe(data, a, b, group, metric):
    """Count changes in either direction and separate any output-limit hits."""
    rows = [r for r in data["cases"] if group == "all" or r["group"] == group]
    changed = [r for r in rows if not r[a]["matches_" + b]]
    limited = [r for r in rows if r[a]["length_limit"] or r[b]["length_limit"]]
    changed_limited = sum(r[a]["length_limit"] or r[b]["length_limit"] for r in changed)
    wins = sum(r[a][metric] and not r[b][metric] for r in rows)
    losses = sum(not r[a][metric] and r[b][metric] for r in rows)
    scores = data[group]["scores"]
    comparison = scores[a]["vs"][b]
    before, after = scores[b][metric], scores[a][metric]
    if not (
        len(rows) == data[group]["questions"]
        and len(changed) + comparison["same_answer"] == len(rows)
        and wins == comparison[metric]["gains"]
        and losses == comparison[metric]["losses"]
        and after - before == wins - losses
        and wins + losses <= len(changed)
    ):
        raise ValueError(f"Inconsistent comparison for {a}, {b}, {group}, {metric}")
    return {
        "file": a,
        "reference": b,
        "group": group,
        "metric": metric,
        "questions": len(rows),
        "file_correct": after,
        "reference_correct": before,
        "changed": len(changed),
        "gained": wins,
        "lost": losses,
        "changed_same_score": len(changed) - wins - losses,
        "either_at_limit": len(limited),
        "changed_at_limit": changed_limited,
        "changed_below_limit": len(changed) - changed_limited,
        "file_bytes_saved": data["memory"][b]["file_bytes"]
        - data["memory"][a]["file_bytes"],
    }


def export(data):
    if set(ORDER) != set(data["memory"]) or data["schema"] != 2:
        raise ValueError("Expected the six-file Glimmer study")
    output = io.StringIO(newline="")
    writer = None
    for a, b in itertools.combinations(ORDER, 2):
        for group in ("all", "human", "machine"):
            for metric in ("exact", "relaxed"):
                row = describe(data, a, b, group, metric)
                if writer is None:
                    writer = csv.DictWriter(
                        output, fieldnames=list(row), lineterminator="\n"
                    )
                    writer.writeheader()
                writer.writerow(row)
    return output.getvalue().encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, help="Write a new CSV instead of checking the published one"
    )
    args = parser.parse_args()
    rows = [summary.convert(r) for r in summary.read(summary.CSV)]
    data = summary.report(rows, summary.digest(summary.CSV))
    if data != json.loads(summary.WEB.read_bytes()):
        raise ValueError("CSV and browser data disagree")
    result = export(data)
    if args.out:
        with args.out.open("xb") as f:
            f.write(result)
    elif OUTPUT.read_bytes() != result:
        raise ValueError("Paired comparisons differ from the published CSV")
    print("Verified 15 pairs, three question groups and both scoring rules")


if __name__ == "__main__":
    main()
