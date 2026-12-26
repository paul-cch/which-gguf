"""Reproduce the 6,804 Puli plans or rebuild the viewer from the exported CSV."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from tools.puli.split import fit

COLUMNS = ["file", "kv_type", "context_tokens", "gpu_layers"] + [
    pool + "_" + kind + "_bytes"
    for pool in ("device", "host")
    for kind in ("model", "context", "compute")
]


def settings():
    return itertools.product(fit.FILES, fit.CACHES, fit.CONTEXTS, range(54))


def parse(lines, layers, limit):
    rows = {}
    it = iter(lines)
    for layer in layers:
        if next(it) != f"model {layer} 52 0 {limit} 0 0":
            raise ValueError(f"Unexpected model header for -ngl {layer}")
        for kv, context in itertools.product(fit.CACHES, fit.CONTEXTS):
            prefix, cache, size, *values = next(it).split()
            if (prefix, cache, int(size)) != ("plan", kv, context) or len(values) != 6:
                raise ValueError(f"Missing plan for {layer} {kv} {context}")
            rows[kv, context, layer] = tuple(map(int, values))
    if next(it, None) is not None:
        raise ValueError("Unexpected trailing output")
    return rows


def run(binary, libdir):
    models, templates = fit.catalog()
    for key in fit.FILES:
        meta = models[key]
        print(meta["credit"], file=sys.stderr)
        with tempfile.TemporaryDirectory() as folder:
            path = fit.model_file(Path(folder), meta, templates[key])
            for i in range(0, 54, 9):
                layers = range(i, i + 9)
                args = [
                    binary,
                    libdir,
                    path,
                    "-",
                    "2048",
                    "131072",
                    "any",
                    *map(str, layers),
                ]
                task = subprocess.run(
                    args, check=True, stdout=subprocess.PIPE, text=True, timeout=600
                )
                for setting, data in parse(
                    task.stdout.splitlines(), layers, meta["limit"]
                ).items():
                    yield (key, *setting), data


def write_csv(dest, data):
    with dest.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(COLUMNS)
        for setting in settings():
            writer.writerow([*setting, *data[setting]])


def load_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader) != COLUMNS:
            raise ValueError("Unexpected CSV header")
        data = {}
        for setting, row in zip(settings(), reader, strict=True):
            if list(map(str, setting)) != row[:4] or len(row) != 10:
                raise ValueError(f"Expected {setting}")
            values = tuple(map(int, row[4:]))
            if min(values) < 0 or max(values) > 40 * 2**30 or not values[3]:
                raise ValueError(f"Unexpected byte count for {setting}")
            data[setting] = values
        return data


def pack(csv_path, dest):
    models, _ = fit.catalog()
    data = load_csv(csv_path)
    # Index identical model, context and compute pairs independently.
    pairs = {}
    plans = {}
    for key in fit.FILES:
        numbers = []
        for kv, context, layer in itertools.product(
            fit.CACHES, fit.CONTEXTS, range(54)
        ):
            row = data[key, kv, context, layer]
            for i in range(3):
                pair = row[i], row[i + 3]
                numbers.append(pairs.setdefault(pair, len(pairs)))
        plans[key] = numbers
    payload = {
        "models": models,
        "catalog": fit.SOURCE,
        "contexts": fit.CONTEXTS,
        "caches": fit.CACHES,
        "files": fit.FILES,
        "pairs": list(pairs),
        "plans": plans,
        "csv": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
    }
    text = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    with dest.open("x", encoding="utf-8", newline="\n") as f:
        f.write("const PuliData=" + text + ";\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", help="Path to the compiled split.cpp Vulkan probe")
    parser.add_argument(
        "--libdir", help="Directory with the llama.cpp backend libraries"
    )
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--js", type=Path)
    args = parser.parse_args()
    if args.split:
        if not args.libdir:
            parser.error("--split requires --libdir")
        write_csv(args.csv, dict(run(args.split, args.libdir)))
    if args.js:
        pack(args.csv, args.js)
    print(f"{len(load_csv(args.csv)):,} plans")


if __name__ == "__main__":
    main()
