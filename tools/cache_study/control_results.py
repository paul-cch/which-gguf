"""Reconcile the 33 follow-up measurements with their 27 original controls."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import controls as study
import mixed_results as mixed

CSV = mixed.DATA / "cache-controls.csv"
PARQUET = mixed.DATA / "cache_controls.parquet"
BROWSER = mixed.PAGE / "control-data.js"
DISABLED = "attention rotation force disabled (LLAMA_ATTN_ROT_DISABLE)"


def same_sample(row, base):
    fields = (
        "repo_id",
        "revision",
        "quant",
        "file_sha256",
        "input_sha256",
        "runtime_revision",
        "context_tokens",
        "chunks",
        "predictions",
        "kv_layers",
        "recurrent_bytes",
        "recurrent_mib",
    )
    mixed.require(
        all(row[field] == base[field] for field in fields), "Different sample or model"
    )
    mixed.require(
        all(1 <= row[k] < math.inf for k in mixed.READINGS)
        and row["ppl"] == row[mixed.READINGS[-1]]
        and row["relative_ppl"] == row["ppl"] / base["ppl"],
        "Invalid perplexity",
    )


def rebuild(folder, original):
    mixed.require(
        json.loads((folder / "protocol.json").read_bytes()) == study.plan(),
        "Wrong follow-up protocol",
    )
    cohort = mixed.models()
    ref = mixed.loaded()
    originals = mixed.rebuild(original)
    mixed.require(
        originals == mixed.decode(mixed.DATA / "mixed-cache.csv"),
        "Original grid changed",
    )
    raw = []
    results = []
    expected = set()
    for i, rotate, k, v in study.CASES:
        stem = f"{i}-{'default' if rotate else 'disabled'}-{k}-{v}"
        expected.add(stem)
        row = mixed.raw_row(folder, stem, cohort[i], k, v, rotate=rotate)
        raw.append(dict(**row, rotation_enabled=rotate))
        log = (folder / f"{stem}.log").read_text(errors="replace")
        mixed.require(
            log.count(DISABLED) == int(not rotate), "Rotation switch mismatch"
        )
        mixed.add_context(folder, stem, row, ref[row["repo_id"], "f16", "f16"])
        base = originals[i * len(mixed.GRID)]
        row.update(
            relative_ppl=row["ppl"] / base["ppl"], rotation_disabled=int(not rotate)
        )
        results.append(row)
    for suffix in ("log", "exit", "json"):
        found = {
            f.stem for f in folder.glob("*." + suffix) if f.name != "protocol.json"
        }
        mixed.require(found == expected, "Incomplete or extra follow-up records")
    mixed.require(
        mixed.csv_bytes(raw) == (folder / "controls.csv").read_bytes(),
        "Raw control CSV changed",
    )
    return results


def check_allocation(row, reference):
    # All three models have equal K and V shapes. Check block counts against
    # their own F16 run. Rotation matrices are separate from the K/V blocks.
    rotations = []
    for side in ("key", "value"):
        field = side + "_bytes"
        fmt = row[side + "_type"]
        mixed.require(
            row[field] * mixed.BLOCK["f16"] == reference[field] * mixed.BLOCK[fmt],
            "Unexpected KV footprint",
        )
        size = row["rotation_" + side[0]]
        expected = (
            0
            if row["rotation_disabled"] or fmt == "f16"
            else reference["expected_" + side]
        )
        mixed.require(size == expected, "Unexpected rotation dimension")
        rotations.append(size)
    hidden = 4 * row["kv_layers"] * sum(n * n for n in rotations)
    mixed.require(
        row["key_bytes"] + row["value_bytes"] == row["kv_bytes"]
        and hidden == row["rotation_bytes"]
        and row["context_bytes"] == row["kv_bytes"] + hidden + row["recurrent_bytes"],
        "Invalid context total",
    )


def minimum(cells, percent=2):
    """Preserve ties. Only consider the 14 runs with default rotation."""
    mixed.require(type(percent) is int and 0 <= percent <= 100, "Invalid threshold")
    default = [row for row in cells if not row["rotation_disabled"]]
    (ref,) = (r for r in default if r["key_type"] == r["value_type"] == "f16")

    def allowed(r):
        return 100 * round(r["ppl"] * 10000) <= (100 + percent) * round(
            ref["ppl"] * 10000
        )

    size = min(r["kv_bytes"] for r in default if allowed(r))
    return [
        (r["key_type"], r["value_type"])
        for r in default
        if allowed(r) and r["kv_bytes"] == size
    ]


def summarize(name, group):
    by_setting = {
        (r["rotation_disabled"], r["key_type"], r["value_type"]): r for r in group
    }
    mixed.require(len(by_setting) == len(group) == 20, "Duplicate run")

    def compare(a, b):
        return mixed.paired(by_setting[a], by_setting[b])

    comparisons = {
        "iq4": compare((0, "iq4_nl", "q4_0"), (0, "q4_0", "q4_0")),
        "rotation": compare((1, "q4_0", "f16"), (0, "q4_0", "f16")),
        "f16": compare((1, "f16", "f16"), (0, "f16", "f16")),
    }
    compact = [
        {
            "k": r["key_type"],
            "v": r["value_type"],
            "off": bool(r["rotation_disabled"]),
            "ppl": r["ppl"],
            "kv": r["kv_bytes"],
            "context": r["context_bytes"],
        }
        for r in group
    ]
    return dict(
        name=name,
        file_sha256=group[0]["file_sha256"],
        settings=compact,
        minimum=minimum(group),
        **comparisons,
    )


def report(rows):
    baseline = mixed.decode(mixed.DATA / "mixed-cache.csv")
    mixed.report(baseline)
    mixed.require(len(rows) == len(study.CASES) == 33, "Missing or extra follow-up run")
    groups = {}
    cohort = mixed.models()
    for i in study.SELECTED:
        grid = baseline[i * len(mixed.GRID) : (i + 1) * len(mixed.GRID)]
        groups[i] = [dict(**r, rotation_disabled=0) for r in grid]
    for row, (i, rotate, k, v) in zip(rows, study.CASES, strict=True):
        group = groups[i]
        mixed.require(
            (row["rotation_disabled"], row["key_type"], row["value_type"])
            == (int(not rotate), k, v),
            "Unexpected rotation, format or order",
        )
        base = group[0]
        same_sample(row, base)
        check_allocation(
            row,
            dict(
                **base,
                expected_key=group[8]["rotation_k"],
                expected_value=group[8]["rotation_v"],
            ),
        )
        group.append(row)
    runs = [summarize(cohort[i][1], group) for i, group in groups.items()]
    return {
        "protocol": study.PROTOCOL,
        "original": mixed.PROTOCOL,
        "runtime": mixed.REV,
        "corpus": mixed.CORPUS,
        "csv_sha256": hashlib.sha256(mixed.csv_bytes(rows)).hexdigest(),
        "results": runs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--logs",
        type=Path,
        help="Directory containing controls/ and trace/ from the two runs",
    )
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.write and not args.logs:
        parser.error("--write requires --logs")
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = (
        rebuild(args.logs / "controls", args.logs / "trace")
        if args.logs
        else mixed.decode(CSV)
    )
    summary = report(rows)
    script = (
        "window.KV_CONTROLS="
        + json.dumps(summary, separators=(",", ":"), allow_nan=False)
        + ";\n"
    )
    if args.write:
        CSV.write_bytes(mixed.csv_bytes(rows))
        (mixed.PAGE / CSV.name).write_bytes(CSV.read_bytes())
        pq.write_table(pa.Table.from_pylist(rows), PARQUET, compression="zstd")
        BROWSER.write_text(script)
    for f in (CSV, mixed.PAGE / CSV.name):
        mixed.require(
            f.read_bytes() == mixed.csv_bytes(rows) and mixed.decode(f) == rows,
            "CSV mismatch",
        )
    mixed.require(pq.read_table(PARQUET).to_pylist() == rows, "Parquet mismatch")
    mixed.require(BROWSER.read_text() == script, "Browser data mismatch")
    print(
        len(rows),
        "follow-up runs,",
        sum(r["predictions"] for r in rows),
        "scored predictions",
    )
    for group in summary["results"]:
        print(
            group["name"],
            "minimum",
            group["minimum"],
            "same cost",
            group["iq4"],
            "without rotation",
            group["rotation"],
            "F16 ratio",
            group["f16"]["ratio"],
        )


if __name__ == "__main__":
    main()
