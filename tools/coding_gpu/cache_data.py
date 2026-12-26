"""Verify the paired CPU runs and rebuild the offline cache inspector and dataset."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import context

DATA = ROOT / "data/coding-cache-checks.csv"
PAGE = ROOT / "docs/coding-models/cache"
REVISIONS = {
    "b13119": "d2640767401fd480bd939b18209b460b57a648a4",
    "b13464": "28c8a81a98cf68ddd47af5d12aa1aacdd1ca6d34",
    "b13638": "cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4",
}
FORMATS = ("default", "f16", "q8_0", "q4_0")


def normalize(row, raw):
    name = row["repo_id"] + ":" + row["quant"]
    version = row["llama_cpp"]
    requested = row["cache_k"]
    if (
        version not in REVISIONS
        or requested not in FORMATS
        or row["cache_v"] != requested
    ):
        raise ValueError(f"{name} has unexpected flags or version")
    actual = "f16" if requested == "default" else requested
    detail = context.details(row["cache_lines"].encode("ascii"))
    if (
        detail
        != [actual, actual, row["kv_mib"], row["recurrent_mib"], row["cache_lines"]]
        or [row["reported_k"], row["reported_v"]] != detail[:2]
    ):
        raise ValueError(f"{name} has inconsistent reported formats or allocations")
    profile = raw["profiles"][row["profile"]]
    amount = profile[actual][str(context.CONTEXT)][0]
    if (
        int(row["context"]) != context.CONTEXT
        or int(row["context_mib"]) != amount // 2**20
    ):
        raise ValueError(f"{name} context differs from the original C API plan")
    if float(row["kv_mib"]) + float(row["recurrent_mib"]) - amount / 2**20 > 0.05:
        raise ValueError(f"{name} components exceed the context plan")
    for field in ("context", "context_mib", "host_model_mib", "compute_mib"):
        row[field] = int(row[field])
    for field in ("kv_mib", "recurrent_mib"):
        row[field] = float(row[field])
    row.update(context_bytes=amount, llama_commit=REVISIONS[version])
    return [amount, row["kv_mib"], row["recurrent_mib"], row["cache_lines"]]


def collect(path=DATA):
    raw = json.loads((ROOT / "docs/coding-models/plans.json").read_bytes())
    builds = {
        source["repo"] + ":" + item["quant"]: (source, item)
        for source in raw["sources"]
        for item in source["variants"]
    }
    if len(builds) != 74 or raw["snapshot"] != "2026-12-26":
        raise ValueError("Check snapshot")
    profiles, full, programs = {}, {}, {}
    checks = []
    layouts = {}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["llama_cpp", *context.FIELDS]:
            raise ValueError("Check the original CSV columns")
        for row in reader:
            name = row["repo_id"] + ":" + row["quant"]
            source, item = builds[name]
            previous = "b13464" if item["architecture"] == "nemochonk" else "b13119"
            version = row["llama_cpp"]
            if (
                version not in (previous, "b13638")
                or row["revision"] != source["revision"]
            ):
                raise ValueError(f"{name} has an unexpected version")
            sha = row["binary_sha256"]
            if (
                len(bytes.fromhex(sha)) != 32
                or programs.setdefault(version, sha) != sha
            ):
                raise ValueError("A planner changed within the sweep")
            row["profile"] = item["profile"]
            values = normalize(row, raw)
            slots = full.setdefault(name, {}).setdefault(version, {})
            if row["cache_k"] in slots:
                raise ValueError(f"{name} repeated a measurement")
            slots[row["cache_k"]] = [*values, row["host_model_mib"], row["compute_mib"]]
            layout = {"architecture": item["architecture"], "layers": item["layers"]}
            if layouts.setdefault(item["profile"], layout) != layout:
                raise ValueError(f"{name} shares a profile with a different layout")
            shared = profiles.setdefault(item["profile"], {})
            if shared.setdefault(row["cache_k"], values) != values:
                raise ValueError(f"{name} has different logged cache entries")
            checks.append(row)
    if len(checks) != 592 or builds.keys() != full.keys() or len(profiles) != 10:
        raise ValueError("Missing models or settings")
    public = []
    for name in sorted(full):
        versions = full[name]
        for slots in versions.values():
            if slots.keys() != set(FORMATS) or slots["default"] != slots["f16"]:
                raise ValueError(f"{name} did not reproduce F16 by default")
        source, item = builds[name]
        (earlier,) = versions.keys() - {"b13638"}
        if any(
            versions[earlier][k][:-1] != versions["b13638"][k][:-1] for k in FORMATS
        ):
            raise ValueError(f"{name} model, cache or state changed between releases")
        public.append([name, source["revision"], item["profile"], earlier])
    doc = {
        "files": public,
        "profiles": [{**layouts[i], **profiles[i]} for i in range(len(profiles))],
        "versions": REVISIONS,
        "planner": raw["llama_cpp"],
        "checks": len(checks),
    }
    return doc, checks


def script(doc):
    payload = json.dumps(doc, separators=(",", ":"), sort_keys=True, allow_nan=False)
    if "<" in payload or ">" in payload:
        raise ValueError("Unexpected content in model data")
    return (
        "/* Rebuild with tools/coding_gpu/cache_data.py */\nconst CacheData = "
        + payload
        + ';\nif (typeof module !== "undefined") module.exports = CacheData;\n'
    ).encode()


def dataset(checks, path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    # The plain CLI Host model column can omit repacked weights. The browser
    # and dataset only use this experiment for context allocations.
    keep = (
        "repo_id",
        "quant",
        "revision",
        "llama_cpp",
        "llama_commit",
        "context",
        "cache_k",
        "cache_v",
        "reported_k",
        "reported_v",
        "context_mib",
        "context_bytes",
        "kv_mib",
        "recurrent_mib",
        "cache_lines",
        "binary_sha256",
    )
    table = pa.Table.from_pylist([{k: row[k] for k in keep} for row in checks])
    with path.open("xb") as file:
        pq.write_table(table, file, compression="zstd")
    if not table.equals(pq.read_table(path)):
        raise ValueError("Column or value mismatch")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true", help="Rebuild the page data")
    cli.add_argument("--parquet", type=Path, help="New dataset output")
    args = cli.parse_args()
    doc, rows = collect()
    content = script(doc)
    target = PAGE / "logs.js"
    if args.write:
        target.write_bytes(content)
    if content != target.read_bytes():
        raise ValueError("Stale cache page data")
    if args.parquet:
        dataset(rows, args.parquet)
    print(
        f"{len(rows)} planner checks on {len(doc['files'])} files in two versions each"
    )
