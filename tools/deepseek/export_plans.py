"""Verify the DeepSeek memory grid and project it into the offline calculator."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path

from convert import HEADER, require
from plans import CACHES, CONTEXTS, sources

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "docs/deepseek-v4-1-flash"
DATA = ROOT / "data/deepseek-1214.csv"


def file_record(f):
    return {k: f[k] for k in ("path", "bytes", "sha256")}


def row_data(rows, src):
    tables = {k: file_record(t) for k, t in src["tables"].items() if k != "MXFP8"}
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


def export(path, write):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    data = row_data(rows, sources())
    target = WEB / "plans.js"
    raw = (
        "window.ENGRAM="
        + json.dumps(data, ensure_ascii=True, separators=(",", ":"))
        + ";\n"
    )
    if write:
        WEB.mkdir(exist_ok=True, parents=True)
        if path.resolve() != DATA.resolve():
            DATA.write_bytes(path.read_bytes())
        target.write_text(raw, encoding="ascii")
    else:
        require(
            DATA.read_bytes() == path.read_bytes()
            and target.read_text(encoding="ascii") == raw,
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
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    export(args.csv, args.write)
