"""Repeat the fixed llama.cpp b13368 comparison on Metal or software Vulkan."""

from __future__ import annotations

import argparse
import csv
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

import layers
from expert_samples import CSV_FIELDS

m = layers.m
BUILD = "7b923e60af99239b876f33c192b736623ab573cf"
DEVICES = ("MTL0", "Vulkan0")
SETTINGS = (0, 14, 16, 18, 40)
COLUMNS = ["llama_commit", "device", *CSV_FIELDS]


def row(item, device, n, rows):
    if (device not in DEVICES or n not in SETTINGS or item["layers"] != 40
            or [(r["kind"], r["name"]) for r in rows] != [("device", device), ("host", "Host")]):
        raise ValueError("Check device, layer count and memory pools")
    values = []
    for r in rows:
        counts = [r[k] for k in ("model", "context", "compute", "self")]
        if (not all(type(v) is int and 0 <= v < 2**30 for v in counts)
                or not counts[0] or counts[3] - sum(counts[:3]) not in (0, 1, 2)):
            raise ValueError("Check memory fields")
        values.extend(counts)
    return [BUILD, device, item["repo"], item["quant"], item["revision"],
            item["layers"], n, 32768, "q8_0", *values]


def run(binary, device, builds):
    items, templates = m.templates(builds)
    options = SimpleNamespace(kv="q8_0", device=device, context=32768, no_kv_offload=False, cpu_moe=False)
    for key in sorted(items):
        with tempfile.TemporaryDirectory() as tmp:
            model = m.device.prepare(Path(tmp), items[key], templates)
            for n in SETTINGS:
                data = m.device.probe(binary, model, options, "all", n_cpu_moe=n)
                yield row(items[key], device, n, data["rows"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default=m.device.BINARY)
    parser.add_argument("--device", choices=DEVICES, required=True)
    parser.add_argument("--build", help="Optional owner/repo:LABEL to limit the comparison to one file")
    args = parser.parse_args()
    binary = shutil.which(args.binary)
    if not binary:
        parser.error(m.device.USAGE)
    builds = layers.selected()
    if args.build:
        if args.build not in builds:
            parser.error("Choose a Qwen4 35B build in data/moe-builds.csv")
        builds = {args.build: builds[args.build]}
    with (m.ROOT / "data/qwen4-expert-backends.csv").open(newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        if next(reader) != COLUMNS:
            raise ValueError("Check the reference columns")
        expected = [r for r in reader if r[1] == args.device and r[2] + ":" + r[3] in builds]
    observed = list(run(binary, args.device, builds))
    if len(observed) != len(expected) or len(expected) != len(builds) * len(SETTINGS):
        raise ValueError("Incomplete set of placements")
    differences = 0
    for data, ref in zip(observed, expected):
        if list(map(str, data[:9])) != ref[:9]:
            raise ValueError("The reference build or setting changed")
        if list(map(str, data[9:])) != ref[9:]:
            print(data[2], data[3], "-ncmoe", data[6], "local MiB", data[9:], "reference", list(map(int, ref[9:])))
            differences += 1
    print(len(observed), "comparisons,", differences, "different on this system")


if __name__ == "__main__":
    main()
