"""Expand the release's grouped, byte-level plans into one row per build and setting."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import measure as m
import pyarrow as pa
import pyarrow.parquet as pq
from export import BUILD, ROW_NAMES

SCHEMA = pa.schema([
    ("repo_id", pa.string()), ("quant", pa.string()), ("model", pa.string()),
    ("revision", pa.string()), ("kv", pa.string()),
    ("context_tokens", pa.int32()), ("requested_mib", pa.int32()),
    ("device_bytes", pa.int64()), ("host_bytes", pa.int64()),
    ("device_change_bytes", pa.int64()), ("warning", pa.string()),
    *((name, pa.int64()) for name in ROW_NAMES[2:9]),
    ("partial_warning", pa.bool_()), ("disabled_warning", pa.bool_()),
    ("file_bytes", pa.int64()), ("expert_bytes", pa.int64()), ("parts", pa.int32()),
    ("physical_blocks", pa.int32()), ("layers", pa.int32()), ("experts", pa.int32()),
    ("context_limit", pa.int32()), ("architecture", pa.string()),
    ("plan_group", pa.string()), ("llama_cpp", pa.string()),
])


def rows(data):
    for source in data["sources"]:
        for build in source["builds"]:
            group = data["groups"][build["group"]]
            shared = dict(
                repo_id=source["repo"], quant=build["quant"], model=source["name"],
                revision=source["revision"], file_bytes=build["bytes"], expert_bytes=build["routed"],
                parts=len(build["files"]), physical_blocks=build["blocks"], layers=group["layers"],
                experts=group["experts"], context_limit=group["limit"], architecture=build["arch"],
                plan_group=group["id"], llama_cpp=data["llama"],
            )
            for kv in data["kv"]:
                grid = group["kv"][kv]["rows"]
                base = {r[0]: sum(r[2:5]) for r in grid if not r[1]}
                for r in grid:
                    device = sum(r[2:5])
                    change = device - base[r[0]] if r[0] in base else None
                    warning = None
                    if r[10]:
                        warning = "disabled"
                    elif r[9]:
                        warning = "partial"
                    elif r[1] and change is None:
                        warning = "unknown"
                    elif r[1] and change <= 0:
                        warning = "unchanged"
                    yield {
                        **shared, "kv": kv, **dict(zip(ROW_NAMES[:9], r[:9], strict=True)),
                        "device_bytes": device, "host_bytes": sum(r[5:8]),
                        "device_change_bytes": change, "warning": warning,
                        "partial_warning": bool(r[9]), "disabled_warning": bool(r[10]),
                    }


def write_table(data, target):
    if (data["schema"] != "which-gguf-moe/1" or data["llama"] != BUILD
            or data["columns"] != list(ROW_NAMES) or data["counts"].get("preview")):
        raise ValueError("Check the archive version and columns")
    expected = data["counts"]["rows"]
    batch = []
    with pq.ParquetWriter(target, SCHEMA, compression="zstd", compression_level=9) as writer:
        for record in rows(data):
            batch.append(record)
            if len(batch) == 8192:
                writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
                batch.clear()
        if batch:
            writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
    table = pq.ParquetFile(target)
    if table.metadata.num_rows != expected or table.schema_arrow != SCHEMA:
        raise ValueError("Unexpected coverage or schema")
    written = (row for b in table.iter_batches(2048, use_threads=False) for row in b.to_pylist())
    for i, (row, want) in enumerate(zip(written, rows(data), strict=True)):
        if row != want:
            raise ValueError(f"Check exported row {i}")
    print(expected, "verified build-specific rows,", target.stat().st_size, "bytes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=m.ROOT / "docs/moe/plans.json.gz")
    parser.add_argument("--output", type=Path, default=m.ROOT / "data/moe_plans.parquet")
    args = parser.parse_args()
    with gzip.open(args.archive, "rb") as file:
        data = json.load(file)
    write_table(data, args.output)


if __name__ == "__main__":
    main()
