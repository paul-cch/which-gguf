"""Verify the paired Qwen4 CLI runs, then export browser data and two Parquet tables."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import re

import pyarrow as pa
import pyarrow.parquet as pq

import expert_windows as study
import inventory
import layers_cli
from export import BUILD

table = study.table
paired = study.paired
m = study.m
MIB = m.MIB
MODEL = "Qwen4-35B-A3B"
LAYER_COUNTS = (120, 123)
POOLS = ("device", "host")
FIELDS = ("model", "context", "compute")
WINDOWS = "qwen4_expert_windows"
LAYERS = "qwen4_expert_layers"


def read(path):
    return json.loads(path.read_bytes())


def require(test, message):
    if not test:
        raise ValueError(message)


def identify(tensors, item, variant, totals):
    """Match every part including publisher shards with metadata but no tensors."""
    key = m.key(item)
    files = item["parts"]
    require(len(files) == len(variant["files"]) and variant["architecture"] == item["architecture"] == "qwen4exp"
            and variant["layers"] == item["layers"] == 40 and variant["context_limit"] == item["limit"] == 2**20,
            f"Model shape changed for {key}")
    names, counts = set(), Counter()
    types = defaultdict(lambda: [0, 0, 0])
    selected = {}
    seen = set()
    for part, (file, meta) in enumerate(zip(files, variant["files"]), 1):
        require(meta == {k: file[k] for k in ("bytes", "sha256", "path")}, f"Check file {part} for {key}")
        group = [r for r in tensors if r["part"] == part]
        require(len(group) == file["tensors"], f"Missing part or tensor for {key}")
        offset = file["bytes"] - file["payload_bytes"]
        for r in sorted(group, key=lambda x: x["file_offset"]):
            name = r["tensor_name"]
            require(name not in names and r["revision"] == item["revision"]
                    and r["architecture"] == item["architecture"] and r["file_path"] == file["path"]
                    and r["file_sha256"] == file["sha256"] and r["file_offset"] == offset,
                    f"Tensor or source mismatch for {key} {name}")
            names.add(name)
            offset += r["tensor_bytes"]
            values = types[r["storage_type"]]
            values[0] += r["tensor_bytes"]
            values[1] += r["elements"]
            values[2] += 1
            if name == "per_layer_token_embd.weight":
                require(r["tensor_bytes"] == variant["lazy_bytes"], "Check the mapped table")
            if not re.search(inventory.EXPERTS, name):
                continue
            match = re.fullmatch(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight", name)
            require(match, f"Unexpected routed tensor {name}")
            i, part_name = match.groups()
            shape = [r["ne0"], r["ne1"], r["ne2"], r["ne3"]]
            target = [512, 2048] if part_name == "down" else [2048, 512]
            require(shape == target + [256, 1] and r["elements"] == 2**28
                    and r["tensor_bytes"] % MIB == 0, f"Check routed tensor size for {name}")
            selected[int(i), part_name] = [r["storage_type"], r["tensor_bytes"]]
            counts[int(i)] += 1
        # Some ggml-org first shards hold only metadata and alignment padding.
        require(offset == file["bytes"] or (not group and 0 <= file["payload_bytes"] < 32),
                f"Unexpected tensor span in {file['path']}")
        seen.add(part)
    require(len(names) == len(tensors) and "per_layer_token_embd.weight" in names
            and {r["part"] for r in tensors} <= seen and types == totals, f"Incomplete layout for {key}")
    require(len(selected) in LAYER_COUNTS and counts == Counter({i: 3 for i in range(len(selected) // 3)}),
            f"Check main and draft blocks for {key}")
    return [selected[i, part] for i in range(len(counts)) for part in table.PARTS]


def layouts():
    catalog = read(m.ROOT / "docs/catalog.json")
    builds = table.selected()
    items, _ = m.templates(builds)
    types = read(m.ROOT / "docs/tensor-types.json")
    data = pq.read_table(m.ROOT / "data/tensor_layouts.parquet", filters=[("model", "=", MODEL)], use_threads=False)
    by_key = defaultdict(list)
    for tensor in data.to_pylist():
        by_key[tensor["repo_id"] + ":" + tensor["quant"]].append(tensor)
    specs = {}
    for source in catalog["sources"]:
        if source["name"] != MODEL:
            continue
        for variant in source["variants"]:
            key = source["repo"] + ":" + variant["quant"]
            require(key in items and key not in specs, f"Model list changed for {key}")
            item = items[key]
            require(item["revision"] == source["revision"], f"Pin changed for {key}")
            totals = {kind: stats for kind, *stats in types[key]}
            weights = identify(by_key[key], item, variant, totals)
            require(sum(w[1] for w in weights) == builds[key], f"Expert bytes changed for {key}")
            specs[key] = (item, weights, variant["lazy_bytes"])
    require(specs.keys() == items.keys() == by_key.keys(), "Catalog and template sets differ")
    return specs


def series(weights):
    """Explicit gate, up and down sums. The optional block 40 stays out of the main model."""
    steps = [0]
    for i in range(40):
        steps.append(steps[-1] + sum(t[1] for t in weights[3*i:3*i+3]))
    return steps


def controls():
    values = {}
    with (m.ROOT / "data/qwen4-expert-backends.csv").open(newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        require(next(reader) == paired.COLUMNS, "Check paired columns")
        for r in reader:
            key = r[2] + ":" + r[3]
            index = (key, r[1], r[8], int(r[7]), int(r[6]))
            require(index not in values and r[0] == paired.BUILD and r[5] == "40", "Unexpected paired control")
            values[index] = (r[4], list(map(int, r[9:])))
    return values


def window_data(folder, device, item, steps, checks):
    key = m.key(item)
    obj = read(folder / table.filename(key))
    rows = obj["records"]
    require((obj["build"], obj["device"], obj["revision"]) == (key, device, item["revision"])
            and [tuple(r[:3]) for r in rows] == list(study.cases(key, device)), f"Check cases for {key}")
    base = {}
    for kv, ctx, n, *values in rows:
        require(len(values) == 8 and all(type(v) is int and 0 <= v < 2**30 for v in values)
                and all(values[i] and 0 <= values[i+3] - sum(values[i:i+3]) <= 2 for i in (0, 4)),
                f"Invalid pooled memory for {key}")
        if n == 0:
            base[kv, ctx] = values
        first = base[kv, ctx]
        moved = first[0] - values[0]
        require(moved == values[4] - first[4] and 0 <= moved * MIB <= steps[n]
                and (values[1], values[5]) == (first[1], first[5]), f"Inconsistent weight shift for {key}")
        if device == "MTL0":
            require(moved * MIB == steps[n], f"Metal shift differs from routed bytes for {key}")
        if (kv, ctx) == ("q8_0", 32768) and n in paired.SETTINGS:
            check = checks.pop((key, device, kv, ctx, n))
            require(check == (item["revision"], values), f"Paired control mismatch for {key}")
    return rows


def web_data(specs, metal, vulkan):
    checks = controls()
    builds = []
    for key in sorted(specs):
        item, weights, lazy = specs[key]
        steps = series(weights)
        kinds = dict(weights)
        require(all(kinds[k] == v for k, v in weights), "Inconsistent type sizes")
        builds.append(dict(
            repo=item["repo"], quant=item["quant"], revision=item["revision"],
            files=[{k: f[k] for k in ("path", "bytes", "sha256")} for f in item["parts"]],
            lazy=lazy, sizes=kinds, tensors=[k for k, _ in weights],
            metal=window_data(metal, "MTL0", item, steps, checks),
            vulkan=window_data(vulkan, "Vulkan0", item, steps, checks),
        ))
    require(not checks, "Missing paired measurements")
    return dict(schema="which-gguf-experts/1", commit=paired.BUILD,
                columns=["kv", "context_tokens", "n_cpu_moe", *paired.COLUMNS[9:]], builds=builds)


def window_table(web):
    for b in web["builds"]:
        for device, source in zip(paired.DEVICES, ("metal", "vulkan")):
            for kv, tokens, n, *values in b[source]:
                yield dict(zip(paired.COLUMNS, [web["commit"], device, b["repo"], b["quant"],
                                               b["revision"], 40, n, tokens, kv, *values], strict=True))


def example(web):
    b = next(b for b in web["builds"] if m.key(b) == study.LONG)
    runs = []
    for kv, ctx, n, *values in b["metal"]:
        if (kv, ctx) != ("q8_0", 32768):
            continue
        rows = [dict(kind=kind, name=name, **dict(zip((*FIELDS, "self"), values[i:i+4], strict=True)))
                for i, kind, name in [(0, "device", "MTL0"), (4, "host", "Host")]]
        runs.append(dict(gpu_layers="all", rows=rows, n_cpu_moe=n))
    return dict(schema="which-gguf-device/1", unit="MiB", context_tokens=32768, kv_type="q8_0", cpu_moe=False,
                kv_offload=True, source="template", repo=b["repo"], revision=b["revision"],
                quant=b["quant"], no_repack=True, runs=runs)


def exact_table(specs, byte_dir, cli_dir, web):
    for build in web["builds"]:
        key = m.key(build)
        item, weights, lazy = specs[key]
        steps = series(weights)
        path = table.filename(key)
        data, cli = read(byte_dir / path), read(cli_dir / path)
        require(data["build"] == cli["build"] == key and data["revision"] == item["revision"]
                and data["files"] == [x["sha256"] for x in item["parts"]], f"Check source shards for {key}")
        normalized = [[kind.upper(), size] for kind, size in data["weights"]]
        require(normalized == weights[:120], f"Routed tensors differ from file headers for {key}")
        plans = data["plans"]
        table.check(plans, normalized)
        layers_cli.compare(data, cli["records"])
        # Compare *model* allocations across versions. Compute buffers can differ.
        coarse = {n: (row[0], row[4]) for kv, c, n, *row in build["vulkan"] if kv == "q8_0" and c == 32768}
        for plan in plans:
            n, bitmap = plan["n"], plan["on_device"]
            require(len(bitmap) == 120 and set(bitmap) <= {0, 1}
                    and len(plan["rows"]) == len(table.SETTINGS), "Missing location or context")
            for (kv, tokens), row in zip(table.SETTINGS, plan["rows"]):
                require(len(row) == 7 and all(type(x) is int and 0 <= x < 2**42 for x in row) and row[6] == lazy,
                        f"Unexpected report for {key}")
                require(coarse[n] == (row[0] // MIB, row[3] // MIB), f"Model changed since b13368 for {key}")
                values = {f"{pool}_{field}_bytes": row[i*3+j] for i, pool in enumerate(POOLS)
                          for j, field in enumerate(FIELDS)}
                yield dict(repo_id=item["repo"], quant=item["quant"], revision=item["revision"],
                           kv=kv, context_tokens=tokens, n_cpu_moe=n, device_bytes=sum(row[:3]),
                           host_bytes=sum(row[3:6]), **values, lazy_bytes=lazy,
                           requested_expert_bytes=steps[n],
                           moved_expert_bytes=plans[0]["rows"][0][0]-row[0],
                           routed_on_device=sum(bitmap), device_mask="".join(map(str, bitmap)),
                           llama_commit=BUILD)


def publish_table(name, rows, out, write):
    path = out / "data" / (name + ".parquet")
    data = pa.Table.from_pylist(list(rows))
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(data, path, compression="zstd", compression_level=9, version="2.6")
    require(pq.read_table(path, use_threads=False).equals(data), f"Published {name} rows differ")
    print(name, data.num_rows, "rows checked", flush=True)


def publish_text(path, body, write):
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body.encode("utf-8"))
    require(path.read_bytes() == body.encode("utf-8"), f"Mismatch at {path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metal", type=Path, required=True)
    parser.add_argument("--vulkan", type=Path, required=True)
    parser.add_argument("--byte-plans", type=Path)
    parser.add_argument("--cli", type=Path)
    parser.add_argument("--root", type=Path, default=m.ROOT, help="Destination for generated files")
    parser.add_argument("--write", action="store_true", help="Generate outputs. The default checks existing files.")
    args = parser.parse_args()
    if bool(args.byte_plans) != bool(args.cli):
        parser.error("--byte-plans and --cli must be provided together")
    specs = layouts()
    web = web_data(specs, args.metal, args.vulkan)
    sample = json.dumps(example(web), indent=2) + "\n"
    export = json.dumps(web, separators=(",", ":"), allow_nan=False)
    publish_text(args.root / "data/qwen4-metal.json", sample, args.write)
    publish_text(args.root / "docs/moe/layers/plans.js", "const ExpertData = " + export + ";\n", args.write)
    publish_table(WINDOWS, window_table(web), args.root, args.write)
    if args.byte_plans:
        publish_table(LAYERS, exact_table(specs, args.byte_plans, args.cli, web), args.root, args.write)


if __name__ == "__main__":
    main()
