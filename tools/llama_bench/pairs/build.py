"""Rebuild the benchmark comparisons, Hub tables and offline data for Which GGUF?"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from pair import COUNTS, DIMS, FIXED, comparisons, verify
from sources import DATA, WEB, check, fetch, load, measurements, sources

COLUMNS = {
    "measurements": [
        "run_id",
        "model",
        "params_b",
        "device",
        "quant",
        "depth",
        "kv",
        "cpu_moe",
        "gpu_layers",
        "tps",
        "sd",
        "high_spread",
        "generation",
        "repeats",
        "backend",
        "build",
        "threads",
        "batch",
        "ubatch",
        "flash_attention",
        "load_mode",
        "date",
        "cpu",
        "host_ram_gib",
        "driver",
        "repo",
        "revision",
        "filename",
        "peak_vram_mib",
        "timings",
        "input_file",
        "record",
        "raw_file",
        "source",
    ],
    "pairs": [
        "pair_id",
        "change",
        "model",
        "params_b",
        "device",
        "a_setting",
        "b_setting",
        "a_tps",
        "b_tps",
        "change_percent",
        "a_sd",
        "b_sd",
        "high_spread",
        "a_id",
        "b_id",
        "depth",
        "quant",
        "kv",
        "cpu_moe",
        "gpu_layers",
        "generation",
        "backend",
        "build",
        "date",
        "source",
        "timings",
        "view_url",
    ],
    "sources": [
        "source",
        "author",
        "title",
        "homepage",
        "repo",
        "revision",
        "license",
        "license_url",
        "files",
    ],
}
CREDIT = ["author", "source_url", "license_url", "homepage"]
NOTES = "CC BY 4.0 · Selected, normalized and paired by Which GGUF? Full credits in sources.json."


def rows_for(name, rows, meta):
    fields = COLUMNS[name]
    result = []
    for row in rows:
        key = row["source"]
        source = meta[key]
        check(set(row) == set(fields), f"Check {name} columns")
        ordered = {k: row[k] for k in fields}
        ordered["source_url"] = source["source"]
        if name != "sources":
            for k in CREDIT:
                if k != "source_url":
                    ordered[k] = source[k]
        result.append(ordered)
    return result


def tables(inputs):
    meta = sources()
    rows = measurements(load(inputs, meta))
    pairs = comparisons(rows)
    verify(rows, pairs)
    credits = []
    for key, item in meta.items():
        credits.append(
            {
                "source": key,
                **{
                    k: item[k]
                    for k in COLUMNS["sources"]
                    if k not in ("source", "files")
                },
                "files": len(item["files"]),
            }
        )
    return {
        k: rows_for(k, values, meta)
        for k, values in [
            ("measurements", rows),
            ("pairs", pairs),
            ("sources", credits),
        ]
    }


def script(tables):
    meta = {
        r["source"]: {
            k: r[k]
            for k in ("author", "title", "homepage", "license_url", "source_url")
        }
        for r in tables["sources"]
    }
    keys = COLUMNS["measurements"]
    runs = [[r[k] for k in keys] for r in tables["measurements"]]
    data = {
        "sources": meta,
        "controls": list(FIXED),
        "axes": list(DIMS),
        "fields": keys,
        "runs": runs,
        "counts": COUNTS,
    }
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    check(not any(c in text for c in ("<", ">", "\u2028", "\u2029")))
    check(
        not any(
            isinstance(value, str)
            and (value.startswith(("/", "~")) or "\\" in value or "../" in value)
            for run in runs
            for value in run
        ),
        "Unexpected local path in benchmark records",
    )
    return (f"/* {NOTES} */\nconst SpeedPairsData = {text};\n").encode()


def parquet(rows):
    import pyarrow as pa
    import pyarrow.parquet as pq

    out = io.BytesIO()
    table = pa.Table.from_pylist(rows)
    check(table.to_pylist() == rows, "Arrow schema mismatch")
    table = table.replace_schema_metadata({"description": NOTES})
    pq.write_table(table, out, version="2.6", compression="zstd", compression_level=6)
    return out.getvalue()


def csv_bytes(rows):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        check(
            not any(
                isinstance(v, str) and v.startswith(("=", "+", "-", "@", "\t", "\r"))
                for v in row.values()
            ),
            "Do not export a spreadsheet formula",
        )
        writer.writerow(
            {k: str(v).lower() if isinstance(v, bool) else v for k, v in row.items()}
        )
    return output.getvalue().encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("inputs", type=Path, help="Directory of the 111 pinned files")
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Download the public inputs into a new directory",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="Rebuild the three Parquet files and the browser data",
    )
    parser.add_argument(
        "--csv", type=Path, help="Write the three CSV tables to a new directory"
    )
    args = parser.parse_args()
    if args.fetch:
        fetch(args.inputs)
    result = tables(args.inputs)
    if args.csv:
        args.csv.mkdir(parents=True, exist_ok=False)
    for name, rows in result.items():
        dest = DATA / (name + ".parquet")
        if args.write:
            dest.write_bytes(parquet(rows))
        import pyarrow.parquet as pq

        check(pq.read_table(dest).to_pylist() == rows, f"Different data in {dest.name}")
        if args.csv:
            (args.csv / (name + ".csv")).write_bytes(csv_bytes(rows))
        print(f"Checked {len(rows):,} rows in {name}")
    file = WEB / "data.js"
    body = script(result)
    if args.write:
        file.write_bytes(body)
    check(file.read_bytes() == body, "Browser data differs")
    print("All recorded settings checked across all unordered pairs.")


if __name__ == "__main__":
    main()
