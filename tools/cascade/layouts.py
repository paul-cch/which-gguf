"""Reproduce the tensor and CPU buffer tables for the pinned Cascade 3 files."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from study import INVENTORY, check_sparse, download, fixture, require

FORMATS = ("f16", "q8_0", "q4_0")
PLANS = ("key_type", "value_type", "context", "weights", "state", "compute")
TENSORS = (
    "part",
    "name",
    "type",
    "elements",
    "offset",
    "size",
    "ne0",
    "ne1",
    "ne2",
    "ne3",
)


def execute(binary, *args):
    child = subprocess.run(
        ["prlimit", "--as=4294967296", "--cpu=180", "--core=0", "--", binary, *args],
        capture_output=True,
        check=True,
        timeout=600,
        text=True,
        stdin=subprocess.DEVNULL,
    )
    return child.stdout.splitlines()


def tensors(lines, parts):
    records, totals, names = [], set(), set()
    stream = iter(lines)
    for pos, part in enumerate(parts):
        *fields, architecture = next(stream).split("\t")
        count, start, alignment, number, length, total = map(int, fields)
        require(
            architecture in (["nemotron_h_moe", "-"] if pos else ["nemotron_h_moe"]),
            "Wrong model",
        )
        require(
            number == pos and length in ((1, 0) if len(parts) == 1 else (len(parts),)),
            "Wrong shard",
        )
        require(
            0 < count <= 10000 and start == part["header_bytes"] and alignment == 32,
            "Bad header",
        )
        totals.add(total)
        end = start
        for _ in range(count):
            name, fmt, *values = next(stream).split("\t")
            elements, offset, size, a, b, c, d, block, stored = map(int, values)
            require(name not in names, "Duplicate tensor")
            names.add(name)
            require(
                min(a, b, c, d, block, stored) > 0 and a % block == 0,
                "Invalid tensor block",
            )
            require(
                a * b * c * d == elements and size == elements // block * stored,
                "Invalid length",
            )
            require(
                start + offset == math.ceil(end / alignment) * alignment,
                "Invalid offset",
            )
            end = start + offset + size
            records.append(
                [pos + 1, name, fmt.upper(), elements, start + offset, size, a, b, c, d]
            )
        require(0 <= part["bytes"] - end < alignment, "Invalid part size")
    require(
        next(stream, None) is None and totals <= {-1, len(records)},
        "Wrong tensor count",
    )
    return sorted(records, key=lambda x: x[1])


def plans(lines, entries):
    layers, parameters, limit = map(int, lines[0].split(","))
    require(
        0 < layers <= 52 and parameters == sum(x[3] for x in entries),
        "Inconsistent shape",
    )
    contexts = [2**n for n in range(11, 21) if 2**n <= limit]
    required = list(itertools.product(FORMATS, FORMATS, contexts))
    data = []
    for line, case in zip(lines[1:], required, strict=True):
        k, v, n, *sizes = line.split(",")
        require((k, v, int(n)) == case, "Unexpected context setting")
        weights, state, compute = map(int, sizes)
        require(min(weights, state, compute) > 0, "Empty buffer")
        data.append([*case, weights, state, compute])
    require(len({x[3] for x in data}) == 1, "Weight allocation changed")
    return layers, parameters, limit, data


def capture(builds, binaries, folder, out, min_free, fetch):
    check_sparse(folder, min_free)
    out.mkdir(mode=0o700)
    logs = []
    with (
        (out / "plans.csv").open("x", newline="") as fp,
        (out / "tensors.csv").open("x", newline="") as ft,
    ):
        p = csv.writer(fp, lineterminator="\n")
        t = csv.writer(ft, lineterminator="\n")
        p.writerow(["first_sha256", *PLANS])
        t.writerow(["first_sha256", *TENSORS])
        for i, build in enumerate(builds, 1):
            require(shutil.disk_usage(folder).free > min_free, "Space reserve reached")
            require(shutil.disk_usage(out).free > min_free, "Space reserve reached")
            key = build["parts"][0]["sha256"]
            with tempfile.TemporaryDirectory(dir=folder) as temp:
                paths = fixture(Path(temp), build, fetch)
                raw = execute(binaries / "tensors", "--layout", *paths)
                layout = tensors(raw, build["parts"])
                allocations = execute(binaries / "memory", paths[0])
                depth, params, cap, grid = plans(allocations, layout)
            logs.append(
                {
                    "first_sha256": key,
                    "layers": depth,
                    "parameters": params,
                    "context_limit": cap,
                }
            )
            p.writerows([key, *row] for row in grid)
            t.writerows([key, *row] for row in layout)
            if i % 10 == 0:
                print(i, "of", len(builds), "layouts", flush=True)
    with (out / "models.json").open("x") as f:
        json.dump(logs, f, indent=2)
        f.write("\n")
    for filename in ("plans.csv", "tensors.csv", "models.json"):
        print(filename, hashlib.sha256((out / filename).read_bytes()).hexdigest())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--binaries", type=Path, required=True, help="directory with memory and tensors"
    )
    cli.add_argument(
        "--temp", type=Path, required=True, help="sparse filesystem on Linux"
    )
    cli.add_argument(
        "--out", type=Path, required=True, help="new directory for CSV output"
    )
    cli.add_argument("--reserve-mib", type=int, default=512)
    cli.add_argument("--fetch-headers", action="store_true", required=True)
    args = cli.parse_args()
    os.umask(0o077)
    require(args.reserve_mib >= 32, "Reserve at least 32 MiB to hold a header")
    capture(
        INVENTORY["builds"],
        args.binaries.resolve(),
        args.temp,
        args.out,
        args.reserve_mib * 2**20,
        download,
    )


if __name__ == "__main__":
    main()
