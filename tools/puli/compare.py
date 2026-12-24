"""Combine complete Puli probe runs without copying generated answers or hidden states."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from probe import CASES, sha

# The first version had the same native path. Its GGUF run included a
# terminal message from llama-completion in the answer, so reject that run.
ORIGINAL_PROBE = "f1b0bfe3cf38656560fe3110ab7527f0b6360b10db62211c37587348b25c65b5"
CORRECTED_PROBE = "37cf841a50034f74f2412fa03ed88acc5dd54b1cb568a38a6104d88303f80f41"


def read(path):
    report = json.loads(path.read_bytes())
    if report.get("release", "1.0") != "1.0":
        raise ValueError("The mapped layout comparison only covers Puli 1.0.")
    allowed = {sha(Path(__file__).with_name("probe.py")), CORRECTED_PROBE}
    if report["engine"] in ("original", "mapped", "precise"):
        allowed.add(ORIGINAL_PROBE)
    if report["program"] not in allowed:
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
