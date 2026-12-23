"""Write typed Hub dataset tables from the public Glimmer measurements."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.csv as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
HERE = ROOT / "docs/muse-glimmer"
TEXT = {"repo", "revision", "quant", "k", "v", "mode", "variant", "image", "rgb_sha256"}
FLOAT = {"mean_cosine", "p05_cosine", "min_cosine", "relative_error"}


def convert(key, size):
    source = DATA / f"glimmer-{key}.csv"
    with source.open() as stream:
        fields = next(csv.reader(stream))
    types = {
        name: pa.string()
        if name in TEXT
        else pa.float64()
        if name in FLOAT
        else pa.int64()
        for name in fields
    }
    table = pc.read_csv(source, convert_options=pc.ConvertOptions(column_types=types))
    if table.num_rows != size or any(col.null_count for col in table.columns):
        raise ValueError(f"Incomplete table {key}")
    return table


def main():
    data = json.loads((HERE / "plans.json").read_text())
    for name, count in (("plans", 7080), ("vision", 42), ("features", 12)):
        table = convert(name, count)
        if name == "plans":
            builds = {(b["repo"], b["quant"]): b for b in data["builds"]}
            files = [
                builds[row["repo"], row["quant"]]["files"]
                for row in table.select(["repo", "quant"]).to_pylist()
            ]
            table = table.append_column(
                "first_file", pa.array([parts[0]["path"] for parts in files])
            )
            table = table.append_column(
                "shards", pa.array([len(parts) for parts in files])
            )
            table = table.append_column(
                "file_bytes",
                pa.array([sum(f["bytes"] for f in parts) for parts in files]),
            )
            table = table.append_column(
                "file_sha256",
                pa.array(["|".join(f["sha256"] for f in parts) for parts in files]),
            )
        else:
            pairs = [data["vision"][name] for name in table["variant"].to_pylist()]
            for field in ("repo", "revision", "path", "sha256"):
                table = table.append_column(field, pa.array([f[field] for f in pairs]))
        target = DATA / f"glimmer_{name}.parquet"
        pq.write_table(table, target, compression="zstd")
        if not pq.read_table(target).equals(table):
            raise ValueError(f"Round trip failed for {target.name}")
        print(target.name, table.num_rows, table.num_columns)


if __name__ == "__main__":
    main()
