"""Collect the Qwen4 -ncmoe comparison on one llama.cpp backend, without weights."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace

import paired

table = paired.layers
m = table.m
LONG = "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS"
WINDOWS = (32768, 131072, 262144)


def cases(key, device):
    for kv in m.TYPES:
        for ctx in WINDOWS:
            # The software Vulkan executable aborted at 256K on F16 and Q8_0.
            # Keep the 256K comparison on Metal and share the shorter windows.
            if device == "Vulkan0" and ctx > 131072:
                continue
            full = kv == "q8_0" and (ctx == 32768 or (ctx == 262144 and key == LONG))
            for n in table.COUNTS if full else (0, 14, 40):
                yield kv, ctx, n


def values(device, rows):
    """Reuse the two-pool, whole-MiB validation from the matched controls."""
    if device not in paired.DEVICES:
        raise ValueError("Check device")
    if [(r["kind"], r["name"]) for r in rows] != [("device", device), ("host", "Host")]:
        raise ValueError("Expected one device and one host pool")
    result = []
    for r in rows:
        counts = [r[k] for k in ("model", "context", "compute", "self")]
        if not (all(type(v) is int and 0 <= v < 2**30 for v in counts)
                and counts[0] and 0 <= counts[3] - sum(counts[:3]) <= 2):
            raise ValueError("Unexpected memory breakdown")
        result.extend(counts)
    return result


def pack(item, device, reports):
    key = m.key(item)
    if set(reports) != set(cases(key, device)):
        raise ValueError("Missing or unexpected placement")
    data = [[*k, *values(device, reports[k])] for k in cases(key, device)]
    return dict(build=key, revision=item["revision"], device=device, records=data)


def collect(binary, directory, item, templates, device, previous=None):
    key = m.key(item)
    reports = dict(previous or {})
    model = m.device.prepare(directory, item, templates)
    for kv, ctx, n in cases(key, device):
        if (kv, ctx, n) in reports:
            continue
        args = SimpleNamespace(kv=kv, device=device, context=ctx, no_kv_offload=False, cpu_moe=False)
        plan = m.device.probe(binary, model, args, "all", n_cpu_moe=n)
        reports[kv, ctx, n] = plan["rows"]
    return pack(item, device, reports)


def write(out, data):
    with (out / table.filename(data["build"])).open("x", encoding="utf-8") as file:
        json.dump(data, file, sort_keys=True, separators=(",", ":"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default=m.device.BINARY)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=paired.DEVICES, required=True)
    parser.add_argument("--build")
    args = parser.parse_args()
    binary = shutil.which(args.binary)
    if not binary:
        parser.error(m.device.USAGE)
    builds = table.selected()
    if args.build:
        if args.build not in builds:
            parser.error("Choose a Qwen4 35B build from data/moe-builds.csv")
        builds = {args.build: builds[args.build]}
    items, templates = m.templates(builds)
    args.out.mkdir(parents=True, exist_ok=True)
    for key in sorted(items):
        if (args.out / table.filename(key)).exists():
            continue
        if shutil.disk_usage(args.out).free < 256 * m.MIB:
            raise OSError("Allow space for headers and reports")
        with tempfile.TemporaryDirectory(dir=args.out) as tmp:
            report = collect(binary, Path(tmp), items[key], templates, args.device)
        write(args.out, report)
        print(key, len(report["records"]), "plans", flush=True)


if __name__ == "__main__":
    main()
