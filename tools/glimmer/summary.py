"""Summarize paired ChartQA outcomes without processing or publishing answer text."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
CSV = DATA / "glimmer-chartqa.csv"
PARQUET = DATA / "glimmer_chartqa.parquet"
WEB = ROOT / "docs/muse-glimmer/scores.json"
VARIANTS = ("int4", "compact", "bf16", "wide", "q8", "q4")
METRICS = ("exact", "relaxed")
FLAGS = (*METRICS, "empty", "length_limit", *("matches_" + k for k in VARIANTS))
INTS = ("row", "cap", "prompt_tokens", "completion_tokens", "server_peak_kib")
TEXT = ("group", "variant", "image_sha256")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def question_order():
    # The earlier Qwen4 run fixes the selected row numbers, groups and image
    # hashes. It used different model settings. Never join on its scores.
    path = DATA / "qwen4-chartqa.csv"
    require(
        digest(path)
        == "8be0a5657e187162cf8efb4a753b6a0ae51eb9afc135dce6ca00b6c028c71d3e",
        "Different question index",
    )
    selected = {
        int(r["row"]): (r["group"], r["image_sha256"])
        for r in read(path)
        if r["variant"] == "bf16"
    }
    require(
        len(selected) == 100
        and len({img for _, img in selected.values()}) == 99
        and Counter(g for g, _ in selected.values()) == {"human": 50, "machine": 50},
        "Wrong sample",
    )
    return selected


def convert(row):
    require(set(row) == {*FLAGS, *INTS, *TEXT, "seconds"}, "Unexpected columns")
    require(all(row[f] in {"True", "False"} for f in FLAGS), "Invalid flag")
    record = {
        **{f: int(row[f]) for f in INTS},
        **{f: row[f] for f in TEXT},
        **{f: row[f] == "True" for f in FLAGS},
        "seconds": float(row["seconds"]),
    }
    require(
        record["cap"] == 256
        and 0 < record["prompt_tokens"] < 4096
        and 0 <= record["completion_tokens"] <= 64
        and record["server_peak_kib"] > 0
        and math.isfinite(record["seconds"])
        and record["seconds"] > 0
        and (not record["exact"] or record["relaxed"])
        and (not record["empty"] or not record["relaxed"]),
        "Invalid trial",
    )
    return record


def pair(rows):
    expected = question_order()
    require(len(rows) == len(expected) * len(VARIANTS), "Incomplete run")
    groups = {i: {} for i in expected}
    for r in rows:
        i, v = r["row"], r["variant"]
        require(
            expected.get(i) == (r["group"], r["image_sha256"])
            and v in VARIANTS
            and v not in groups[i],
            "Unmatched or repeated trial",
        )
        groups[i][v] = r
    for family in groups.values():
        require(set(family) == set(VARIANTS), "Missing projector")
        for r in family.values():
            for base in VARIANTS:
                ref = family[base]
                same = r["matches_" + base]
                require(
                    r["prompt_tokens"] == ref["prompt_tokens"]
                    and same == ref["matches_" + r["variant"]]
                    and (r["variant"] != base or same)
                    and (not (r["empty"] and ref["empty"]) or same)
                    and (not (r["exact"] and ref["exact"]) or same),
                    "Inconsistent comparison",
                )
                if same:
                    require(
                        all(r[f] == ref[f] for f in FLAGS if f != "length_limit"),
                        "Identical answer scored differently",
                    )
    return list(groups.values())


def differences(families, variant, base):
    counts = {"same_answer": sum(f[variant]["matches_" + base] for f in families)}
    for metric in METRICS:
        pairs = Counter((f[variant][metric], f[base][metric]) for f in families)
        gains, losses = pairs[True, False], pairs[False, True]
        require(
            gains + losses + counts["same_answer"] <= len(families),
            "Score changed on an identical answer",
        )
        counts[metric] = {
            "gains": gains,
            "losses": losses,
            "both_right": pairs[True, True],
            "both_wrong": pairs[False, False],
        }
    return counts


def group(families):
    totals = {}
    for key in VARIANTS:
        totals[key] = {
            **{
                k: sum(f[key][k] for f in families)
                for k in (*METRICS, "empty", "length_limit")
            },
            "vs": {
                base: differences(families, key, base)
                for base in VARIANTS
                if base != key
            },
        }
    return {"questions": len(families), "scores": totals}


def report(rows, sha):
    families = pair(rows)
    memory = {
        r["variant"]: {
            "file_bytes": int(r["file_bytes"]),
            "vision_bytes": int(r["total"]),
        }
        for r in read(DATA / "glimmer-vision.csv")
        if r["limit"] == "256" and r["variant"] in VARIANTS
    }
    require(set(memory) == set(VARIANTS), "Missing vision plan")
    for v in VARIANTS:
        # Peak is a high-water mark for a whole server process, not per prompt.
        memory[v]["peak_kib"] = max(f[v]["server_peak_kib"] for f in families)
    return {
        "schema": 2,
        "csv_sha256": sha,
        "image_limit": 256,
        "primary": ["compact", "int4"],
        "followup": ["q8", "bf16"],
        "memory": memory,
        "all": group(families),
        **{
            g: group([f for f in families if f["int4"]["group"] == g])
            for g in ("human", "machine")
        },
        "cases": [
            {
                "row": f["int4"]["row"],
                "group": f["int4"]["group"],
                **{v: {name: f[v][name] for name in FLAGS} for v in VARIANTS},
            }
            for f in families
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=CSV, type=Path)
    parser.add_argument("--write", action="store_true", help="Build release data")
    args = parser.parse_args()
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = [convert(r) for r in read(args.csv)]
    summary = report(rows, digest(args.csv))
    table = pa.Table.from_pylist(rows)
    contents = json.dumps(summary, separators=(",", ":"), allow_nan=False) + "\n"
    if args.write:
        if args.csv.resolve() != CSV.resolve():
            CSV.write_bytes(args.csv.read_bytes())
        pq.write_table(table, PARQUET, compression="zstd")
        WEB.write_text(contents, encoding="utf-8")
    require(digest(CSV) == summary["csv_sha256"], "CSV mismatch")
    require(pq.read_table(PARQUET).equals(table), "Parquet mismatch")
    require(WEB.read_text(encoding="utf-8") == contents, "Wrong browser data")
    for name in ("all", "human", "machine"):
        print(name, json.dumps(summary[name], sort_keys=True))


if __name__ == "__main__":
    main()
