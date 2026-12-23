"""Generate typed, aggregate-only Hugging Face tables from the two public result CSVs."""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from pyarrow import csv
from results import DATA, answers, features, read

SCHEMAS = {
    "features": {
        "image": pa.string(),
        "width": pa.int32(),
        "height": pa.int32(),
        "rgb_sha256": pa.string(),
        "projector": pa.string(),
        "projector_sha256": pa.string(),
        "file_bytes": pa.int64(),
        "image_tokens": pa.int32(),
        "mean_cosine": pa.float64(),
        "p05_cosine": pa.float64(),
        "min_cosine": pa.float64(),
        "relative_l2": pa.float64(),
        "byte_identical": pa.bool_(),
    },
    "chartqa": {
        "row": pa.int32(),
        "variant": pa.string(),
        "group": pa.string(),
        "image_sha256": pa.string(),
        "exact": pa.bool_(),
        "relaxed": pa.bool_(),
        "prompt_tokens": pa.int32(),
        "completion_tokens": pa.int32(),
        "length_limit": pa.bool_(),
        "matches_bf16": pa.bool_(),
    },
}


def export(path: Path, name: str):
    columns = SCHEMAS[name]
    rows = read(path)
    if set(rows[0]) != columns.keys():
        raise ValueError(f"Unexpected columns in {path.name}")
    (features if name == "features" else answers)(rows)
    table = csv.read_csv(
        path,
        convert_options=csv.ConvertOptions(column_types=columns),
        read_options=csv.ReadOptions(use_threads=False),
    ).select(list(columns))
    if len(table) != len(rows) or any(t.null_count for t in table.columns):
        raise ValueError(f"Incomplete table from {path.name}")
    out = DATA / f"qwen4_{name}.parquet"
    pq.write_table(table, out, compression="zstd")
    if not table.equals(pq.read_table(out)):
        raise ValueError("Parquet readback differs from CSV")
    print(out.name, table.num_rows, "rows")


if __name__ == "__main__":
    export(DATA / "qwen4-vision-features.csv", "features")
    export(DATA / "qwen4-chartqa.csv", "chartqa")
