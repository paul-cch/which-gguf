"""Combine complete Puli probe runs without copying generated answers or hidden states."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from probe import CASES, sha


def read(path):
    report = json.loads(path.read_bytes())
    if report["program"] != sha(Path(__file__).with_name("probe.py")):
        raise ValueError(f"{path.name} was generated with a different probe.")
    rows = report["cases"]
    if [r["case"] for r in rows] != [case for case, _, _ in CASES]:
        raise ValueError("Incomplete or reordered probes")
    if not all(type(r[k]) is bool for r in rows for k in ("nonempty", "matches")):
        raise ValueError("Missing completion flags")
    return report


def compare(reports):
    base = reports["original"]
    if not {"original", "mapped", "precise"} <= set(reports) or set(reports) - {
        "original",
        "mapped",
        "precise",
        "gguf",
    }:
        raise ValueError("Provide the three CPU checks and optionally the GGUF one.")
    if reports["mapped"]["output_token_sha256"] != base["output_token_sha256"]:
        raise ValueError(
            "Generated token IDs changed between original and mapped files."
        )
    for name, r in reports.items():
        for row, ref in zip(r["cases"], base["cases"], strict=True):
            for key in ("case", "prompt_sha256", "prompt_tokens"):
                if row[key] != ref[key]:
                    raise ValueError("The tokenized inputs differ")
            yield {
                "engine": name,
                "case": row["case"],
                "prompt_tokens": row["prompt_tokens"],
                "prompt_sha256": row["prompt_sha256"],
                "nonempty": int(row["nonempty"]),
                "matched": int(row["matches"]),
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    reports = {r["engine"]: r for r in map(read, args.reports)}
    if len(reports) != len(args.reports):
        raise ValueError("Duplicate run")
    rows = list(compare(reports))
    with args.out.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for name, r in reports.items():
        print(r["credit"])
        print(
            name,
            sum(row["matches"] for row in r["cases"]),
            "of",
            len(r["cases"]),
            "matched. Peak RSS",
            round(r["peak_rss_kib"] / 2**20, 2),
            "GiB.",
        )


if __name__ == "__main__":
    main()
