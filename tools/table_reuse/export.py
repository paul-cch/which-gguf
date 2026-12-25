"""Recreate both public tables from the picker index and llama-fit-params results."""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

if __package__:
    from . import gguf_reuse as gg
else:
    import gguf_reuse as gg

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs/reuse"
DATA = ROOT / "data"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def export(index, report):
    require(
        report["schema"] == index["schema"] == 1
        and report["runtime"] == index["engine"]
        and report["llama_fit_params_sha256"] == index["cpu_sha256"]
        and index["flags"] == gg.FLAGS.split(),
        "Mixed runtimes",
    )
    columns = [
        "source",
        "target",
        "repack_host_model_mib",
        "repack_host_context_mib",
        "repack_host_compute_mib",
        "host_model_mib",
        "host_context_mib",
        "host_compute_mib",
    ]
    require(report["columns"] == columns, "Unexpected measurement columns")
    results = {(r[0], r[1]): r[2:] for r in report["rows"]}
    files = index["files"]
    records = index["records"]
    builds = {b["id"]: b for b in index["builds"]}
    require(len(results) == len(report["rows"]), "Duplicate measurement")
    require(len(builds) == len(index["builds"]), "Duplicate target")
    require(len({x["id"] for x in files}) == len(files), "Duplicate source")
    require(
        len({(x["repo"], x["revision"], x["path"]) for x in files}) == len(files),
        "Duplicate path",
    )
    table_rows, matches = [], []
    for src in files:
        digest = src["sha256"]
        entry = records[digest]
        family = src["id"].split("/")[0]
        options = gg.transfers(index, src)
        table_rows.append(
            {
                "model": family,
                "source": src["id"],
                "repo_id": src["repo"],
                "revision": src["revision"],
                "path": src["path"],
                "file_sha256": digest,
                "file_bytes": entry["size"],
                "format": entry["format"],
                "gguf_width": entry["shape"][0],
                "gguf_rows": entry["shape"][1],
                "header_bytes": entry["header_bytes"],
                "header_sha256": entry["header_sha256"],
                "tensor_bytes": entry["payload_bytes"],
                "padding_bytes": entry["padding_bytes"],
                "part_number": entry["part"],
                "part_count": entry["parts"],
                "example_file_sha256": entry["group"],
                "available_switches": len(options),
            }
        )
        for item in options:
            target = item["target"]
            dest = builds[target]
            row = results.pop((src["id"], target), None)
            require(
                row is not None
                and row == dest["repack_print"] + dest["mib"]
                and len(row) == 6
                and all(isinstance(n, int) and n > 0 for n in row),
                "Missing or inconsistent host plan",
            )
            require(target.split("/")[0] == family, "Mixed models")
            require(
                item["skip"] not in [f["path"] for f in item["files"]],
                "Unnecessary table download",
            )
            matches.append(
                {
                    "model": family,
                    "source": src["id"],
                    "target": target,
                    "table_format": entry["format"],
                    "source_repo": src["repo"],
                    "source_revision": src["revision"],
                    "local_table": src["path"],
                    "local_sha256": digest,
                    "target_repo": item["repo"],
                    "target_revision": item["revision"],
                    "skip_path": item["skip"],
                    "skip_sha256": item["table_sha256"],
                    "identical_file": item["identical_file"],
                    "first_path": item["files"][0]["path"],
                    "parts_needed": len(item["files"]),
                    "fresh_bytes": item["fresh_bytes"],
                    "download_bytes": item["download_bytes"],
                    "saved_bytes": item["saved_bytes"],
                    "context_tokens": 32768,
                    "cache": "f16",
                    "runtime": report["runtime"],
                    **dict(zip(columns[2:], row, strict=True)),
                }
            )
    require(not results, "Unexpected extra measurements")
    return table_rows, matches


def csv_bytes(rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()


def main():
    import pyarrow as pa
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="rebuild CSV and Parquet")
    args = parser.parse_args()
    index, _ = gg.load()
    report = json.loads((DATA / "gguf-table-measurements.json").read_bytes())
    files, switches = export(index, report)
    for name, rows in [("tables", files), ("switches", switches)]:
        path = PAGE / (name + ".csv")
        dataset = DATA / ("gguf_" + name + ".parquet")
        # Keep the browser download compact. Parquet carries both complete
        # revisions, checksums and the two sets of printed memory columns.
        if name == "switches":
            keys = (
                "source",
                "target",
                "table_format",
                "identical_file",
                "parts_needed",
                "fresh_bytes",
                "download_bytes",
                "saved_bytes",
                "skip_path",
                "first_path",
            )
            raw = csv_bytes([{k: row[k] for k in keys} for row in rows])
        else:
            raw = csv_bytes(rows)
        if args.write:
            path.write_bytes(raw)
            pq.write_table(pa.Table.from_pylist(rows), dataset, compression="zstd")
        require(path.read_bytes() == raw, "Check " + path.name)
        require(pq.read_table(dataset).to_pylist() == rows, "Check " + dataset.name)
        print(name, len(rows), "rows")
    print("Different whole-file hashes", sum(not r["identical_file"] for r in switches))
    print(
        "Across publishers",
        sum(r["source"].split("/")[1] != r["target"].split("/")[1] for r in switches),
    )
    print("Destination choices", len({r["target"] for r in switches}))


if __name__ == "__main__":
    main()
