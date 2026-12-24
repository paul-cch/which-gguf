"""Verify the DeepSeek memory grid and project it into the offline calculator."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path

from convert import FINAL, HEADER, TARGET, require
from plans import CACHES, CONTEXTS, sources

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "docs/deepseek-v4-1-flash"
DATA = ROOT / "data/deepseek-1214.csv"


def file_record(f):
    return {k: f[k] for k in ("path", "bytes", "sha256")}


def row_data(rows, src):
    tables = {k: file_record(t) for k, t in src["tables"].items() if k != "MXFP8"}
    ptq = json.loads(Path(__file__).with_name("ptq.json").read_bytes())
    report = json.loads(DATA.with_name("deepseek-1214-conversion.json").read_bytes())
    require(
        ptq["sha256"] == report["output_sha256"]
        and ptq["bytes"] == report["output_bytes"] == FINAL
        and ptq["path"] == TARGET
        and src["tables"]["MXFP8"]["sha256"] == report["input_sha256"],
        "Different conversion",
    )
    tables["PTQ1_0"] = ptq
    builds = {
        k: {
            "slot": v["slot"],
            "table": v["table"],
            "parts": list(map(file_record, v["parts"])),
        }
        for k, v in src["builds"].items()
    }
    targets = set(itertools.product(builds, tables, CONTEXTS, CACHES))
    profiles = []
    models = {q: {code: [] for code in tables} for q in builds}
    index = {}
    for row in rows:
        key = q, code, _n, _kv = (
            row["quant"],
            row["engram"],
            int(row["context_tokens"]),
            row["cache"],
        )
        require(key in targets and key not in index, "Unexpected or duplicate plan")
        build = builds[q]
        full = sum(p["bytes"] for p in build["parts"])
        main = full - build["parts"][build["slot"] - 1]["bytes"]
        sz = tables[code]["bytes"]
        require(
            row["bundled"] == build["table"]
            and int(row["skip_part"]) == build["slot"]
            and int(row["total_parts"]) == len(build["parts"]),
            "Wrong shard",
        )
        require(
            [int(row[k + "_bytes"]) for k in ("original", "main", "table", "download")]
            == [full, main, sz, main + sz],
            "Wrong download size",
        )
        model, lazy, ctx, compute, total = (
            int(row[k + "_bytes"])
            for k in ("model", "lazy", "context", "compute", "total")
        )
        require(
            lazy == (sz - HEADER + 31) // 32 * 32
            and total == model + ctx + compute
            and 0 < lazy < model
            and min(ctx, compute) > 0,
            "Inconsistent memory report",
        )
        fits = [int(row[k + "_mib"]) for k in ("model", "context", "compute")]
        require(
            fits[:2] == [model // 2**20, ctx // 2**20]
            and int(row["total_mib"]) == sum(fits),
            "Wrong fit-print cross-check",
        )
        index[key] = (model, lazy, ctx, compute)
    require(set(index) == targets, "Missing plans")
    for q, code in itertools.product(builds, tables):
        grid = [index[q, code, n, kv] for n, kv in itertools.product(CONTEXTS, CACHES)]
        require(len({v[:2] for v in grid}) == 1, "Inconsistent model sizes")
        profile = [list(v[2:]) for v in grid]
        if profile not in profiles:
            profiles.append(profile)
        models[q][code] = [*grid[0][:2], profiles.index(profile)]
    return {
        "repo": src["repo"],
        "revision": src["revision"],
        "builds": builds,
        "tables": tables,
        "contexts": CONTEXTS,
        "caches": CACHES,
        "profiles": profiles,
        "models": models,
        "plans": len(index),
    }


def export(path, write, ptq=None):
    raw_csv = path.read_bytes()
    if ptq:
        title, body = ptq.read_bytes().split(b"\n", 1)
        require(
            raw_csv.startswith(title + b"\n") and raw_csv.endswith(b"\n"),
            "Different CSV format",
        )
        raw_csv += body
    rows = list(csv.DictReader(raw_csv.decode("ascii").splitlines()))
    data = row_data(rows, sources())
    target = WEB / "plans.js"
    raw = (
        "window.ENGRAM="
        + json.dumps(data, ensure_ascii=True, separators=(",", ":"))
        + ";\n"
    )
    if write:
        WEB.mkdir(exist_ok=True, parents=True)
        if raw_csv != (DATA.read_bytes() if DATA.exists() else None):
            DATA.write_bytes(raw_csv)
        target.write_text(raw, encoding="ascii")
    else:
        require(
            DATA.read_bytes() == raw_csv and target.read_text(encoding="ascii") == raw,
            "Regenerate the public files",
        )
    print(
        "Validated",
        data["plans"],
        "plans and",
        len(data["profiles"]),
        "context profiles",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("csv", type=Path, nargs="?", default=DATA)
    cli.add_argument(
        "--ptq", type=Path, help="Append the separate converted-table sweep"
    )
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    export(args.csv, args.write, args.ptq)
