"""Convert the four Puli results and 28 token counts into Hub dataset tables."""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import retrieval


def tables():
    report = retrieval.check(json.loads((HERE / "retrieval.json").read_bytes()))
    summary = retrieval.to_csv(report)
    retrieval.require(
        summary == (HERE / "retrieval.csv").read_bytes(),
        "CSV differs from run summaries",
    )
    inputs = list(csv.DictReader(io.StringIO(summary.decode())))
    runs = []
    for run, row in zip(report["runs"], inputs, strict=True):
        retrieval.require(
            run["status"] == "completed" and run["final_answer"], "Missing answer"
        )
        result = {**run, **report["settings"], **report["environment"]}
        result.update(
            {
                k: report[k]
                for k in ("date", "model", "revision", "kit_sha256", "credit")
            }
        )
        result["records"] = int(row["records"])
        for mark, found in zip(retrieval.MARKS, result.pop("found"), strict=True):
            result[mark.lower() + "_offset"] = int(row[mark.lower() + "_offset"])
            result[mark.lower() + "_found"] = found
        runs.append(result)
    counts = []
    with (HERE / "counts.csv").open(newline="", encoding="utf-8") as f:
        for record in csv.DictReader(f):
            for field in (
                "puli_prompt_tokens",
                "input_tokens",
                "reply_cap",
                "total_with_cap",
            ):
                record[field] = int(record[field])
            n = record["puli_prompt_tokens"]
            retrieval.require(
                n in retrieval.LENGTHS
                and record["prompt_sha256"]
                == retrieval.INPUTS[str(n)]["prompt_sha256"],
                "Counts refer to another prompt",
            )
            retrieval.require(
                record["input_tokens"] > 0
                and record["reply_cap"] == 512
                and record["input_tokens"] + 512 == record["total_with_cap"],
                "Check length and reply budget",
            )
            counts.append(record)
    by_model = {r["source"] for r in counts}
    pairs = {(r["source"], r["puli_prompt_tokens"]) for r in counts}
    retrieval.require(
        len(counts) == len(pairs) == 28 and len(by_model) == 7,
        "Need four counts from each model",
    )
    puli = [r for r in counts if r["source"] == report["model"]]
    retrieval.require(
        len(puli) == 4
        and all(
            r["input_tokens"] == r["puli_prompt_tokens"]
            and r["revision"] == report["revision"]
            for r in puli
        ),
        "Check Puli counts",
    )
    return {"three_codes": runs, "three_codes_counts": counts}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--out", type=Path, help="Write to a new directory instead of checking data/"
    )
    args = cli.parse_args()
    directory = args.out or HERE.parents[2] / "data"
    if args.out:
        directory.mkdir()
    for name, rows in tables().items():
        target = directory / f"{name}.parquet"
        if args.out:
            pq.write_table(pa.Table.from_pylist(rows), target, compression="zstd")
        retrieval.require(pq.read_table(target).to_pylist() == rows, "Check " + name)
        print(name, len(rows), "verified rows")
