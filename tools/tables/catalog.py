"""Rebuild the pinned table list and column types from the dataset files."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "docs/data/catalog.js"
DATE = "2026-12-26"
RELEASE = "kv-choices-viewer-v1.2.0"
GIT = RELEASE  # The browser also verifies each file against the manifest.
HUB = "main"  # Navigation only. The reader never gets data from this mutable ref.


def field_type(t):
    if pa.types.is_string(t):
        return "text"
    if pa.types.is_integer(t):
        return "integer"
    if pa.types.is_boolean(t):
        return "boolean"
    if pa.types.is_floating(t):
        return "number"
    if pa.types.is_list(t):
        return "list"
    raise ValueError(f"Unknown column type {t}")


def catalog(root=ROOT):
    card = (root / "hub/dataset.md").read_text(encoding="utf-8").split("---\n")[1]
    matches = re.findall(
        r"^  - config_name: (\w+)\n(?:    default: true\n)?"
        r"    data_files:\n      - split: (train|test)\n"
        r"        path: (data/[\w-]+\.parquet)$",
        card,
        re.MULTILINE,
    )
    configs = {k: (split, name) for k, split, name in matches}
    if not configs or len(configs) != card.count("config_name:"):
        raise ValueError("Check the dataset configuration and split names")
    if len({path for _, path in configs.values()}) != len(configs):
        raise ValueError("Each config must have its own file")
    with (HERE / "guide.tsv").open(encoding="utf-8", newline="") as src:
        entries = list(csv.DictReader(src, delimiter="\t"))
    tables = []
    for record in entries:
        name = record["id"]
        split, path = configs.pop(name)
        file = root / path
        raw = file.read_bytes()
        doc = pq.ParquetFile(file)
        kinds = {field.name: field_type(field.type) for field in doc.schema_arrow}
        first = record.pop("first").split()
        if len(set(first)) != len(first) or set(first) - set(kinds):
            raise ValueError(f"Check the visible columns for {name}")
        order = first + [key for key in kinds if key not in first]
        if not all(re.fullmatch(r"[a-zA-Z_]\w*", key) for key in kinds):
            raise ValueError(f"Check column names in {name}")
        if "file_row_number" in kinds:
            raise ValueError("DuckDB reserves file_row_number in this reader")
        tables.append(
            dict(
                **record,
                path=path,
                split=split,
                rows=doc.metadata.num_rows,
                size=len(raw),
                sha256=hashlib.sha256(raw).hexdigest(),
                fields={key: kinds[key] for key in order},
                visible=len(first),
            )
        )
    if configs or {row["path"] for row in tables} != {
        p.relative_to(root).as_posix() for p in (root / "data").glob("*.parquet")
    }:
        raise ValueError("Check guide.tsv against the dataset card and files")
    return {
        "git": GIT,
        "hub": HUB,
        "date": DATE,
        "tag": RELEASE,
        "rows": sum(r["rows"] for r in tables),
        "size": sum(r["size"] for r in tables),
        "tables": tables,
    }


def script(data):
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return "globalThis.GGUF_DATA = " + raw.replace("<", "\\u003c") + ";\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    values = catalog()
    payload = script(values).encode()
    if args.check:
        if OUT.read_bytes() != payload:
            raise SystemExit("Catalog out of date")
    else:
        OUT.write_bytes(payload)
    print(
        f"{len(values['tables'])} tables, {values['rows']:,} rows, {values['size']:,} bytes"
    )
