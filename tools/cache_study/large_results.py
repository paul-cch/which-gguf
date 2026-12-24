"""Verify the sealed two-model cache report and export its exact memory breakdown."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

if __package__:
    from . import large
    from . import mixed_results as mixed
else:
    import large
    import mixed_results as mixed

require = mixed.require
DATA = mixed.DATA
PAGE = mixed.PAGE
REPORT = DATA / "large-cache.json"
CSV = DATA / "large-cache.csv"
PARQUET = DATA / "large_cache.parquet"
BROWSER = PAGE / "large-data.js"
NAMES = {"glimmer": "Muse-Glimmer-1.5-30B", "qwen4": "Qwen4-35B-A3B-Engram"}
F16, Q8, Q4 = mixed.TYPES
BLOCK = mixed.BLOCK
MIB = 2**20


def layout(spec):
    """Infer K and V block counts separately, with the other side held at F16.

    Q8_0 and Q4_0 rotate the same axes and store 34 and 18 bytes per block.
    The state and rotation terms cancel when taking their difference.
    """
    totals = spec["context_bytes"]

    def side(reverse):
        def size(fmt):
            return totals["f16:" + fmt if reverse else fmt + ":f16"]

        blocks, rem = divmod(size(Q8) - size(Q4), BLOCK[Q8] - BLOCK[Q4])
        require(blocks > 0 and not rem, "Invalid KV block count")
        rotation = size(Q8) - totals[F16] + blocks * (BLOCK[F16] - BLOCK[Q8])
        require(rotation >= 0, "Negative rotation allocation")
        return blocks, rotation

    k_blocks, k_rot = side(False)
    v_blocks, v_rot = side(True)
    fixed = totals[F16] - (k_blocks + v_blocks) * BLOCK[F16]
    require(fixed >= 0, "Negative recurrent state")
    result = {}
    for k, v in mixed.GRID:
        key = k_blocks * BLOCK[k]
        value = v_blocks * BLOCK[v]
        rotate = (0 if k == F16 else k_rot) + (0 if v == F16 else v_rot)
        total = totals[k if k == v else f"{k}:{v}"]
        require(key + value + rotate + fixed == total, "Cache components do not add up")
        result[k, v] = {
            "key_bytes": key,
            "value_bytes": value,
            "kv_bytes": key + value,
            "rotation_bytes": rotate,
            "recurrent_bytes": fixed,
            "context_bytes": total,
        }
    return result


def check_readings(row, sizes):
    require(
        row["status"] == "ok" and row["exit"] == 0 and not row["stop"],
        "Incomplete case",
    )
    require(
        row["predictions"] == large.PREDICTIONS
        and row["context_bytes"] == sizes["context_bytes"],
        "Invalid sample or context",
    )
    cumulative = row["cumulative_ppl"]
    require(
        len(cumulative) == large.CHUNKS
        and cumulative[-1] == row["ppl"]
        and all(
            type(value) in (float, int)
            and math.isfinite(value)
            and value >= 1
            and round(value, 4) == value
            for value in cumulative
        ),
        "Invalid cumulative perplexity",
    )
    require(
        re.fullmatch("[0-9a-f]{64}", row["log_sha256"])
        and row["peak_kib"] > 0
        and 0 < row["seconds"] < math.inf,
        "Missing run record",
    )
    buffers = row["buffers_mib"]
    require(
        set(buffers) == {"KV", "rotation", "RS"} and buffers["KV"],
        "Missing buffer list",
    )
    for group, column in [
        ("KV", "kv_bytes"),
        ("rotation", "rotation_bytes"),
        ("RS", "recurrent_bytes"),
    ]:
        values = buffers[group]
        require(all(0 <= v < math.inf for v in values), "Invalid buffer size")
        require(
            abs(math.fsum(values) - sizes[column] / MIB) <= len(values) * 0.005001,
            "Reported " + group + " memory differs from the computed layout",
        )
    require(
        abs(row["kv_mib"] - sizes["kv_bytes"] / MIB) <= len(buffers["KV"]) * 0.005001,
        "Different KV buffer totals",
    )


def pair(first, second):
    """Per-passage comparison using the conservative rounding limits of mixed.md."""
    require(
        first["repo_id"] == second["repo_id"]
        and first["revision"] == second["revision"]
        and first["quant"] == second["quant"],
        "Different builds",
    )
    wins = losses = 0
    for i in range(1, large.CHUNKS + 1):
        a, b = mixed.chunk_interval(first, i), mixed.chunk_interval(second, i)
        wins += a[1] < b[0]
        losses += b[1] < a[0]
    return {
        "ratio": first["ppl"] / second["ppl"],
        "lower": wins,
        "higher": losses,
        "unresolved": large.CHUNKS - wins - losses,
    }


def canonical(report):
    return (
        json.dumps(report, sort_keys=True, allow_nan=False, separators=(",", ":"))
        + "\n"
    ).encode()


def export(report):
    require(
        {k: v for k, v in report.items() if k not in ("results", "omitted")}
        == large.identity(),
        "Different test protocol, code or inputs",
    )
    require(
        report["omitted"] == [] and len(report["results"]) == len(large.TESTS),
        "Incomplete report",
    )
    require(large.SPEC["corpus"]["sha256"] == mixed.CORPUS, "Different corpus")
    models = large.SPEC["models"]
    cache = {name: layout(spec) for name, spec in models.items()}
    rows = []
    groups = {name: {} for name in NAMES}
    for (name, k, v), row in zip(large.TESTS, report["results"], strict=True):
        require(
            (row["model"], row["key_type"], row["value_type"]) == (name, k, v),
            "Unexpected test order",
        )
        sizes = cache[name][k, v]
        check_readings(row, sizes)
        spec = models[name]
        ref = groups[name]
        baseline = ref[F16, F16]["ppl"] if ref else row["ppl"]
        readings = {
            field: val
            for field, val in zip(
                mixed.READINGS[: large.CHUNKS], row["cumulative_ppl"], strict=True
            )
        }
        r = dict(
            model=name,
            repo_id=spec["repo_id"],
            revision=spec["revision"],
            quant=spec["quant"],
            file_sha256=spec["files"][0]["sha256"],
            second_file_sha256=spec["files"][1]["sha256"]
            if len(spec["files"]) == 2
            else None,
            input_sha256=mixed.CORPUS,
            runtime_revision=mixed.REV,
            context_tokens=large.CTX,
            threads=large.THREADS,
            chunks=large.CHUNKS,
            predictions=large.PREDICTIONS,
            no_repack=True,
            key_type=k,
            value_type=v,
            **sizes,
            kv_mib=row["kv_mib"],
            ppl=row["ppl"],
            relative_ppl=row["ppl"] / baseline,
            **readings,
            peak_kib=row["peak_kib"],
            seconds=row["seconds"],
            log_sha256=row["log_sha256"],
        )
        rows.append(r)
        ref[k, v] = r
    require(
        len(rows) == 18 and sum(r["predictions"] for r in rows) == 73656,
        "Wrong number of tests",
    )
    summaries = []
    for name, group in groups.items():
        spec = models[name]
        cells = []
        for key in mixed.GRID:
            r = group[key]
            cells.append(
                {
                    "ppl": r["ppl"],
                    "key": r["key_bytes"],
                    "value": r["value_bytes"],
                    "rotation": r["rotation_bytes"],
                    "context": r["context_bytes"],
                    "peak": r["peak_kib"] * 1024,
                }
            )
        directory = "IQ3_XXS/" if name == "glimmer" else "UD-IQ2_XXS/"
        summaries.append(
            {
                "name": NAMES[name],
                "repo": spec["repo_id"],
                "revision": spec["revision"],
                "quant": spec["quant"],
                "files": [
                    {
                        "path": directory + f["name"],
                        "bytes": f["bytes"],
                        "sha256": f["sha256"],
                    }
                    for f in spec["files"]
                ],
                "cells": cells,
                "state": group[F16, F16]["recurrent_bytes"],
                "paired": pair(group[Q8, Q4], group[Q4, Q8]),
            }
        )
    return rows, {
        "protocol": report["protocol"],
        "runtime": mixed.REV,
        "corpus": mixed.CORPUS,
        "report_sha256": hashlib.sha256(canonical(report)).hexdigest(),
        "formats": mixed.TYPES,
        "results": summaries,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report", type=Path, help="The complete, checked report.json from large.py"
    )
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.write and args.report is None:
        parser.error("--write requires --report")
    import pyarrow as pa
    import pyarrow.parquet as pq

    raw = (args.report or REPORT).read_bytes()
    report = json.loads(raw)
    require(canonical(report) == raw, "Report encoding changed")
    rows, summary = export(report)
    encoded = mixed.csv_bytes(rows)
    script = (
        "window.KV_LARGE="
        + json.dumps(summary, allow_nan=False, separators=(",", ":"))
        + ";\n"
    )
    if args.write:
        REPORT.write_bytes(raw)
        CSV.write_bytes(encoded)
        (PAGE / CSV.name).write_bytes(encoded)
        pq.write_table(pa.Table.from_pylist(rows), PARQUET, compression="zstd")
        BROWSER.write_text(script)
    require(REPORT.read_bytes() == raw, "Different report")
    require(
        CSV.read_bytes() == encoded == (PAGE / CSV.name).read_bytes(), "CSV mismatch"
    )
    require(pq.read_table(PARQUET).to_pylist() == rows, "Parquet mismatch")
    require(BROWSER.read_text() == script, "Browser data mismatch")
    print(
        summary["report_sha256"],
        len(rows),
        "cases",
        sum(r["predictions"] for r in rows),
        "predictions",
    )
    for item in summary["results"]:
        print(item["name"], item["paired"])
        for key, cell in zip(mixed.GRID, item["cells"], strict=True):
            print(*key, cell["ppl"], cell["context"] / MIB, "MiB")


if __name__ == "__main__":
    main()
