"""Verify both synthetic expert runs and export individual ggml calls as Parquet."""

import argparse
import csv
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from expert_summary import COLUMNS, require, summarize

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "docs/expert-cpu"
DATA = ROOT / "data"
OUT = DATA / "expert_timings.parquet"
RUNS = (
    ("pinned", "timings.csv", "validation.txt", "expert-cpu.json"),
    ("unpinned", "runner.csv", "runner-validation.txt", "expert-runner.json"),
)


def observations():
    rows = []
    for run, timings, log, report in RUNS:
        raw = APP / timings
        results = summarize(raw, APP / log)
        require(results == json.loads((DATA / report).read_bytes()), "summary differs")
        with raw.open(encoding="ascii", newline="") as stream:
            for record in csv.DictReader(stream):
                row = {
                    "run": run,
                    "shape": record["shape"],
                    "storage_type": record["type"].upper(),
                }
                for name in COLUMNS:
                    if name not in ("shape", "type"):
                        row[name] = int(record[name])
                rows.append(row)
    require(len(rows) == 20736, "incomplete timing grid")
    return pa.Table.from_pylist(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--write", action="store_true", help="create a new file, never replace"
    )
    args = cli.parse_args()
    table = observations()
    if args.write:
        with OUT.open("xb") as dest:
            pq.write_table(table, dest, compression="zstd", row_group_size=5184)
    require(table.equals(pq.read_table(OUT)), "Parquet records differ from the CSVs")
    print(
        table.num_rows, "synthetic calls match", OUT.name, OUT.stat().st_size, "bytes"
    )
