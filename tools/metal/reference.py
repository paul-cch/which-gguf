"""Reproduce the Apple M3 memory table from llama-fit-params reports.

The source of the memory fields is the planner's JSONL event, in whole MiB.
Use --measure to repeat a subset or the full study on a Mac. Use --write
with complete recordings, or run without arguments to verify both tables.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/moe"))
import measure  # noqa: E402

CATALOG = "305815088bd9d4238961e9e04bcb4b797db9a8fbd60a016f5d90638f853e7be8"
ARCHIVE = "7eb29190219f2be2aa27cfb6976ec1dc8e5278cc007bda00060ea804d9fe1799"
VERSIONS = {
    13368: "7b923e60af99239b876f33c192b736623ab573cf",
    13638: "cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4",
}
COLUMNS = [f"{pool}_{name}_mib" for pool in ("metal", "host")
           for name in ("model", "context", "compute", "self")]
MIB = 2**20
INDEX = "docs/apple-metal.json.gz"
FIELDS = [f"{pool}_{name}_bytes" for pool in ("metal", "host")
          for name in ("model", "context", "compute")]
EXACT = [*FIELDS, "chat_metal_compute_bytes", "chat_host_compute_bytes"]
BROWSER = [*COLUMNS, "plan_bytes", "chat_bytes"]
TABLE = "data/apple_metal.parquet"


def require(condition, note):
    if not condition:
        raise ValueError(note)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def validate(values):
    require(len(values) == 8 and all(type(n) is int and 0 <= n < 2**25 for n in values),
            "Check whole-MiB fields")
    for start in (0, 4):
        model, state, work, total = values[start:start + 4]
        require(total - model - state - work in (0, 1, 2), "Inconsistent planner rounding")
    require(values[0] > 0 and values[3] > 0, "Expected Metal model allocation")
    return values


def flatten(rows):
    require([(r["kind"], r["name"]) for r in rows] == [("device", "MTL0"), ("host", "Host")],
            "Expected one Metal and one host allocation")
    return validate([r[k] for r in rows for k in ("model", "context", "compute", "self")])


def whole(values):
    """Truncate each field independently, including each pool total."""
    return [v // MIB for pool in (values[:3], values[3:6]) for v in (*pool, sum(pool))]


def exact(values, report):
    require(len(values) == 8 and all(type(n) is int and 0 <= n < 2**50 for n in values),
            "Check byte counts")
    require(whole(values) == validate(report), "Byte fields disagree with llama-fit-params")
    full = sum(values[:6])
    one = full - values[2] - values[5] + values[6] + values[7]
    return full, one


def version(item):
    return 13638 if item["architecture"] == "nemochonk" else 13368


def load():
    raw = (ROOT / "docs/catalog.json").read_bytes()
    require(digest(raw) == CATALOG and measure.device.SHA256 == ARCHIVE, "Check the catalog and sizing archive")
    catalog = json.loads(raw)
    builds = {src["repo"] + ":" + b["quant"]: (src, b) for src in catalog["sources"] for b in src["variants"]}
    items, blobs = measure.templates(builds)
    groups = defaultdict(list)
    for k in sorted(items):
        src, b = builds[k]
        item = items[k]
        inputs = [(p["template"], p["payload_bytes"]) for p in item["parts"]]
        group = digest(json.dumps(inputs, separators=(",", ":")).encode())
        file_ids = [(f["path"], f["bytes"], f["sha256"]) for f in b["files"]]
        parts = [(p["path"], p["bytes"], p["sha256"]) for p in item["parts"]]
        require(file_ids == parts and src["revision"] == item["revision"] and b["layers"] == item["layers"]
                and b["architecture"] == item["architecture"] and b["context_limit"] == item["limit"],
                "Catalog and template disagree for " + k)
        groups[group].append(k)
    refs = {k: (group, keys[0]) for group, keys in groups.items() for k in keys}
    cases = {}
    for key in builds:
        _, b = builds[key]
        options = catalog["profiles"][b["profile"]]
        cases[key] = {(kv, int(n)): sizes for kv in measure.TYPES for n, sizes in options[kv].items()}
    require((len(builds), len(groups), sum(map(len, cases.values()))) == (2185, 2034, 46032),
            "Incomplete catalog")
    for k, (_, rep) in refs.items():
        require(cases[k].keys() == cases[rep].keys() and version(items[k]) == version(items[rep]),
                "Grouped settings differ for " + k)
    return SimpleNamespace(catalog=catalog, builds=builds, refs=refs, groups=groups,
                           cases=cases, items=items, blobs=blobs)


def names(src, only=None, build=None):
    if only and only not in src.builds:
        raise ValueError("Choose a catalog build using owner/repository:quant")
    for keys in src.groups.values():
        rep = keys[0]
        if (not only or only in keys) and (not build or version(src.items[rep]) == build):
            yield rep


def paired(tool, model, cases):
    args = [tool, str(model), *(str(arg) for pair in cases for arg in pair)]
    result = subprocess.run(args, check=True, stdout=subprocess.PIPE, timeout=300)
    rows = result.stdout.decode("ascii").splitlines()
    require(len(rows) == 2 * len(cases), "Incomplete output comparison")
    by_case = {}
    for pair, line_a, line_b in zip(cases, rows[::2], rows[1::2], strict=True):
        kv, ctx = pair
        a, b = line_a.split(), line_b.split()
        require(len(a) == len(b) == 9 and a[:3] == [kv, str(ctx), "0"] and b[:3] == [kv, str(ctx), "1"],
                "Unexpected output settings")
        x, y = [list(map(int, row[3:])) for row in (a, b)]
        require(all(x[i] == y[i] for i in (0, 1, 3, 4)), "Weight or context allocations changed")
        by_case[pair] = [*x, y[2], y[5]]
    return by_case


def run(src, binary, selected, tool=None):
    binary = shutil.which(binary)
    if not binary:
        raise ValueError("Install llama-fit-params and check --list-devices for MTL0")
    if tool:
        tool = shutil.which(tool)
        require(tool, "Build outputs.cpp and pass its location with --outputs")
    for k in selected:
        with tempfile.TemporaryDirectory() as tmp:
            model = measure.device.prepare(Path(tmp), src.items[k], src.blobs)
            sizes = paired(tool, model, src.cases[k]) if tool else {}
            for kv, ctx in src.cases[k]:
                args = SimpleNamespace(device="MTL0", kv=kv, context=ctx, no_kv_offload=False, cpu_moe=False)
                rows = measure.device.probe(binary, model, args, "all")["rows"]
                report = flatten(rows)
                values = sizes.get((kv, ctx))
                if values is not None:
                    exact(values, report)
                yield k, kv, ctx, report, values


def expected(src):
    return {(k, kv, n) for k in names(src) for kv, n in src.cases[k]}


def read_reports(src, paths):
    plans = {}
    for path in paths:
        with path.open(encoding="utf-8") as file:
            for line in file:
                name, kv, size, data, values = json.loads(line)
                require(values is not None, "Use --outputs for a complete replay")
                exact(values, data)
                key = (name, kv, size)
                require(key not in plans, "Duplicate plan")
                plans[key] = (data, values)
    require(plans.keys() == expected(src), "Incomplete or unexpected results")
    return plans


def table_row(src, k, kv, n, data, values):
    source, b = src.builds[k]
    item = src.items[k]
    build = version(item)
    shape, rep = src.refs[k]
    state, work = src.cases[k][kv, n]
    # Two self fields, each truncated downward independently.
    total = data[3] + data[7] + 2
    cpu = b["model_bytes"] + state + work
    plan, chat = exact(values, data)
    return dict(
        model=source["name"], quant=b["quant"], context_tokens=n, kv_type=kv,
        upper_gib=total / 1024, upper_mib=total, **dict(zip(COLUMNS, data)),
        plan_bytes=plan, chat_bytes=chat, plan_minus_chat_bytes=plan - chat, **dict(zip(EXACT, values)),
        cpu_total_bytes=cpu, upper_minus_cpu_bytes=total * MIB - cpu,
        file_bytes=sum(f["bytes"] for f in b["files"]), shard_count=len(b["files"]),
        repo_id=source["repo"], revision=source["revision"], first_file=b["files"][0]["path"],
        architecture=b["architecture"], context_limit=b["context_limit"],
        layout_sha256=shape, measured_as=rep, device="MTL0", chip="Apple M3", gpu_layers="all",
        flash_attention=True, n_seq_max=1, n_batch=512, n_ubatch=128, n_threads=2,
        llama_build=build, llama_cpp=VERSIONS[build], cpu_llama_cpp=src.catalog["llama_cpp"],
        snapshot=src.catalog["snapshot"],
    )


def outputs(src, plans):
    import pyarrow as pa
    ids, profiles, builds, rows = {}, [], {}, []
    for k in src.builds:
        _, rep = src.refs[k]
        profile = {kv: {} for kv in measure.TYPES}
        for kv, n in src.cases[k]:
            data, values = plans[rep, kv, n]
            row = table_row(src, k, kv, n, data, values)
            profile[kv][str(n)] = [row[name] for name in BROWSER]
            rows.append(row)
        encoded = json.dumps(profile, separators=(",", ":"))
        if encoded not in ids:
            ids[encoded] = len(profiles)
            profiles.append(profile)
        builds[k] = [version(src.items[k]), ids[encoded]]
    index = dict(schema=1, catalog_sha256=CATALOG, snapshot=src.catalog["snapshot"],
                 device="Apple M3", versions=VERSIONS, columns=BROWSER, measured=len(plans),
                 rows=len(rows), builds=builds, profiles=profiles)
    return pa.Table.from_pylist(rows), (json.dumps(index, separators=(",", ":")) + "\n").encode()


def restore(src, table):
    plans = {}
    fields = ["repo_id", "quant", "measured_as", "kv_type", "context_tokens", *COLUMNS, *EXACT]
    for row in table.select(fields).to_pylist():
        k = row["repo_id"] + ":" + row["quant"]
        if row["measured_as"] != k:
            continue
        key = (k, row["kv_type"], row["context_tokens"])
        require(key not in plans, "Repeated representative")
        plans[key] = (validate([row[col] for col in COLUMNS]), [row[col] for col in EXACT])
    require(plans.keys() == expected(src), "Missing or unexpected representative")
    return plans


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choices = parser.add_mutually_exclusive_group()
    choices.add_argument("--measure", type=Path, help="Record a new JSONL file with the selected settings")
    choices.add_argument("--write", nargs="+", type=Path, help="Rebuild the public table and index from reports")
    parser.add_argument("--binary", default="llama-fit-params")
    parser.add_argument("--outputs", help="Path to the outputs.cpp executable to include both byte plans")
    parser.add_argument("--only", help="Repeat one repository:quant layout")
    parser.add_argument("--build", type=int, choices=VERSIONS, help="Select rows for this reference version")
    parser.add_argument("--root", type=Path, default=ROOT, help="Output or verification directory")
    args = parser.parse_args()
    if (args.only or args.build or args.outputs) and not args.measure:
        parser.error("--only, --build and --outputs require --measure")
    src = load()
    index, table = args.root / INDEX, args.root / TABLE
    if args.measure:
        keys = list(names(src, args.only, args.build))
        require(keys, "No matching layouts for this version")
        saved = json.loads(gzip.decompress(index.read_bytes()))
        n = different = 0
        with args.measure.open("x", encoding="utf-8") as file:
            for k, kv, size, data, values in run(src, args.binary, keys, args.outputs):
                file.write(json.dumps([k, kv, size, data, values]) + "\n")
                ref = saved["profiles"][saved["builds"][k][1]][kv][str(size)]
                fields = data if values is None else [*data, *exact(values, data)]
                if fields != ref[:len(fields)]:
                    different += 1
                    print(k, kv, size, "local", fields, "reference", ref)
                n += 1
        print(n, "plans checked,", different, "different on this system")
        return
    import pyarrow.parquet as pq
    if args.write:
        plans = read_reports(src, args.write)
        arrow, blob = outputs(src, plans)
        for path in (index, table):
            path.parent.mkdir(exist_ok=True, parents=True)
            require(not path.exists(), "Use a fresh output directory")
        pq.write_table(arrow, table, compression="zstd", compression_level=9)
        with index.open("xb") as file, gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0) as stream:
            stream.write(blob)
    saved = pq.read_table(table)
    restored = restore(src, saved)
    expected_table, body = outputs(src, restored)
    require(saved.equals(expected_table) and gzip.decompress(index.read_bytes()) == body, "Published fields differ")
    print(len(restored), "direct plans,", len(src.builds), "builds,", saved.num_rows, "verified rows")


if __name__ == "__main__":
    main()
