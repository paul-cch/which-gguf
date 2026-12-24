"""Summarize three runs per scorer and check the context calculator's memory chart."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from mixed_results import csv_bytes, require
from score_memory import CASES, ORDERS, PROPOSAL, TOOLS, inputs

ROOT = Path(__file__).resolve().parents[2]
SCORES = ROOT / "data/scoring-memory.csv"
BROWSER = ROOT / "docs/context-length/scoring.js"
PEAKS = [tool + "_peak_kib" for tool in TOOLS]


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def summarize(rows):
    expected = [(repo, n) for repo, sizes in CASES for n in sizes]
    require(len(rows) == len(expected) * len(ORDERS), "Expected all rounds")
    result = []
    for i, (repo, n) in enumerate(expected):
        runs = rows[i :: len(expected)]
        first = runs[0]
        require(
            first["repo_id"] == repo
            and first["quant"] == "Q4_K_M"
            and int(first["context_tokens"]) == n
            and int(first["predictions"]) == n // 2 - 1
            and first["streaming_evaluator_revision"] == PROPOSAL
            and first["input_sha256"] == inputs.CORPUS_SHA,
            "Unexpected case or evaluator",
        )
        vocab = int(first["vocab"])
        require(
            int(first["batch_output_bytes"]) == 512 * vocab * 4
            and int(first["stock_copy_bytes"]) == 2 * n * vocab
            and int(first["stock_capacity_bytes"]) == 4 * n * vocab,
            "Unexpected logit sizes",
        )
        for j, row in enumerate(runs, 1):
            require(
                row["repetition"] == str(j)
                and row["program_order"] == "/".join(ORDERS[j]),
                "Missing round or incorrect program order",
            )
            variable = {"repetition", "program_order", *PEAKS}
            require(
                row.keys() == first.keys()
                and all(row[k] == first[k] for k in row.keys() - variable),
                "Changed scores, buffers, files or executable",
            )
        peaks = [sorted(int(r[k]) for r in runs) for k in PEAKS]
        require(all(p[0] > 0 and len(p) == 3 for p in peaks), "Invalid RSS")
        result.append(
            dict(
                model=repo.split("/")[1]
                .removesuffix("-Instruct-GGUF")
                .removesuffix("-GGUF"),
                context=n,
                ppl=first["ppl"],
                peaks=peaks,
            )
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rounds", nargs=3, type=Path, help="Three round directories in order"
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="Regenerate the chart from the published CSV",
    )
    args = parser.parse_args()
    if args.rounds and args.write:
        parser.error("Use --write only for the published data.")
    if args.rounds:
        rows = [r for d in args.rounds for r in read(d / "comparison.csv")]
    else:
        rows = read(SCORES)
        require(csv_bytes(rows) == SCORES.read_bytes(), "Unexpected CSV layout")
    summary = summarize(rows)
    print(
        "Peak RSS in MiB, median [min, max]. Columns are official, rebuilt and streaming."
    )
    for row in summary:
        labels = [
            f"{mid / 1024:.1f} [{lo / 1024:.1f}, {hi / 1024:.1f}]"
            for lo, mid, hi in row["peaks"]
        ]
        print(row["model"], row["context"], "PPL", row["ppl"], *labels)
    if not args.rounds:
        data = json.dumps(summary, separators=(",", ":"), allow_nan=False)
        text = "window.SCORING_RUNS=" + data.replace("<", "\\u003c") + ";\n"
        if args.write:
            BROWSER.write_text(text, encoding="utf-8")
        require(
            BROWSER.read_text(encoding="utf-8") == text, "Memory chart differs from CSV"
        )


if __name__ == "__main__":
    main()
