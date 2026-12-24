"""Build or check the two context verification tables for the Hugging Face viewer."""

import argparse
from pathlib import Path

import pyarrow.parquet as pq
from pyarrow import csv

DATA = Path(__file__).resolve().parents[2] / "data"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="Regenerate the Parquet files"
    )
    args = parser.parse_args()
    for stem, rows in (("context-loaded", 18), ("scoring-memory", 15)):
        source = DATA / f"{stem}.csv"
        target = DATA / (stem.replace("-", "_") + ".parquet")
        table = csv.read_csv(source)
        if table.num_rows != rows or any(col.null_count for col in table.columns):
            raise ValueError(f"Check the rows and missing values in {source.name}")
        if args.write:
            pq.write_table(table, target, compression="zstd")
        if not pq.read_table(target).equals(table):
            raise ValueError(f"{target.name} differs from {source.name}")
        print(f"{target.name} matches all {rows} rows in {source.name}")


if __name__ == "__main__":
    main()
