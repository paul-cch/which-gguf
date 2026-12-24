"""Validate the synthetic expert timing grid and summarize paired CPU observations."""

import argparse
import csv
import hashlib
import itertools
import json
import re
import statistics
from collections import Counter
from pathlib import Path

TYPES = (
    "MXFP4",
    "IQ2_XXS",
    "IQ2_XS",
    "IQ2_S",
    "IQ3_XXS",
    "IQ3_S",
    "Q2_K",
    "Q3_K",
    "Q4_K",
)
# Encoded byte counts per group of 256 values, including quantization scales.
STRIDES = dict(zip(TYPES, (136, 66, 74, 82, 98, 110, 84, 110, 144), strict=True))
SHAPES = {"gate_up": (5120, 2304, 6, 1), "down": (2304, 5120, 6, 6)}
COLUMNS = [
    "shape",
    "round",
    "position",
    "rep",
    "type",
    "cols",
    "rows",
    "active",
    "slots",
    "bytes",
    "cpu_ns",
    "wall_ns",
    "minor_faults",
    "major_faults",
    "voluntary",
    "involuntary",
]
ROUNDS = 36
CALLS = 16


def require(ok, text):
    if not ok:
        raise ValueError(text)


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def read(path):
    grid = {}
    sequences = {s: [[] for _ in range(ROUNDS)] for s in SHAPES}
    with path.open(newline="") as stream:
        data = csv.DictReader(stream)
        require(data.fieldnames == COLUMNS, "unexpected timing schema")
        for line, row in enumerate(data):
            index, rep = divmod(line, CALLS)
            require(set(row) == set(COLUMNS), "malformed timing row")
            shape, typ = row["shape"], row["type"].upper()
            require(shape in SHAPES and typ in TYPES, "unexpected format or shape")
            ints = {}
            for name in set(COLUMNS) - {"type", "shape"}:
                require(re.fullmatch(r"[0-9]+", row[name]), "invalid " + name)
                ints[name] = int(row[name])
            rnd = ints["round"]
            dims = tuple(ints[k] for k in ("cols", "rows", "active", "slots"))
            require(dims == SHAPES[shape], "unexpected tensor dimensions")
            require(
                ints["bytes"] == STRIDES[typ] * 70778880 // 256,
                "incorrect encoded size",
            )
            require(ints["wall_ns"] > 0, "missing timing")
            require(
                0 <= rnd < ROUNDS
                and ints["rep"] == rep
                and ints["position"] == index % 9
                and rnd == (index // 9) % ROUNDS
                and index // (ROUNDS * 9) == list(SHAPES).index(shape),
                "missing or reordered trial",
            )
            key = shape, rnd, typ
            if rep == 0:
                require(key not in grid, "duplicate format")
                grid[key] = Counter()
                sequences[shape][rnd].append(typ)
            require(sequences[shape][rnd][-1] == typ, "format changed during block")
            block = grid[key]
            block.update(
                {name: ints[name] for name in COLUMNS[COLUMNS.index("cpu_ns") :]}
            )
            block["zeros"] += int(ints["cpu_ns"] == 0)
            block["calls"] += 1
            block["bytes"] = ints["bytes"]
    require(len(grid) == len(SHAPES) * ROUNDS * len(TYPES), "incomplete timing grid")
    for block in grid.values():
        require(block["calls"] == CALLS and block["cpu_ns"] > 0, "invalid block")
        for field in ("cpu_ns", "wall_ns"):
            block[field] /= CALLS
    for orders in sequences.values():
        for i in range(0, ROUNDS, 18):
            block = orders[i : i + 18]
            pairs = Counter(
                pair for order in block for pair in itertools.pairwise(order)
            )
            require(
                pairs
                == Counter({pair: 2 for pair in itertools.permutations(TYPES, 2)}),
                "unbalanced adjacent pairs",
            )
            for column in zip(*block, strict=True):
                require(
                    Counter(column) == Counter({k: 2 for k in TYPES}),
                    "unbalanced positions",
                )
    return grid


def validate(log):
    lines = log.read_text().splitlines()
    require(len(lines) == 19, "incomplete validation")
    values = {}
    for line in lines[:-1]:
        fields = re.fullmatch(
            r"(gate_up|down) (\w+) (\d+) bytes, 192 checked rows, relative RMS (0[.]\d+)",
            line,
        )
        require(fields, "unexpected validation line")
        shape, typ, n, error = fields.groups()
        typ = typ.upper()
        require(
            typ in STRIDES
            and int(n) == STRIDES[typ] * 70778880 // 256
            and float(error) < 0.05,
            "failed float reference",
        )
        values[(shape, typ)] = float(error)
    require(len(values) == 18, "missing float reference")
    match = re.fullmatch(r"Peak RSS \(Linux KiB\) (\d+)", lines[-1])
    require(match and int(match.group(1)) > 0, "missing peak RSS")
    return values, int(match.group(1))


def summarize(path, log):
    grid = read(path)
    errors, rss = validate(log)
    stats = []
    for shape in SHAPES:
        baseline = [grid[shape, i, "Q3_K"]["cpu_ns"] for i in range(ROUNDS)]
        for t in TYPES:
            trials = [grid[shape, i, t] for i in range(ROUNDS)]
            cpu = [r["cpu_ns"] for r in trials]
            ratios = [n / ref for n, ref in zip(cpu, baseline, strict=True)]
            q25, q50, q75 = statistics.quantiles(cpu, method="inclusive")
            stats.append(
                dict(
                    shape=shape,
                    storage_type=t,
                    bytes=trials[0]["bytes"],
                    n=len(trials),
                    cpu_q25_ms=round(q25 / 1e6, 6),
                    cpu_median_ms=round(q50 / 1e6, 6),
                    cpu_q75_ms=round(q75 / 1e6, 6),
                    wall_median_ms=round(
                        statistics.median(r["wall_ns"] for r in trials) / 1e6, 6
                    ),
                    median_paired_cpu_ratio_to_q3_k=round(statistics.median(ratios), 6),
                    faster_than_q3_k=sum(x < 1 for x in ratios),
                    relative_rms=errors[shape, t],
                    **{
                        k: sum(r[k] for r in trials)
                        for k in (
                            "zeros",
                            "minor_faults",
                            "major_faults",
                            "voluntary",
                            "involuntary",
                        )
                    },
                )
            )
    return {
        "schema": 1,
        "synthetic": True,
        "operator": "ggml_mul_mat_id",
        "threads": 1,
        "active_experts": 6,
        "active_values": 70778880,
        "rounds_per_shape": ROUNDS,
        "calls_per_block": CALLS,
        "blocks": len(grid),
        "calls": len(grid) * CALLS,
        "zero_cpu_deltas": sum(block["zeros"] for block in grid.values()),
        "checked_output_cells": 192 * len(errors),
        "peak_rss_kib": rss,
        "timing_sha256": digest(path),
        "validation_sha256": digest(log),
        "results": stats,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("timings", type=Path)
    cli.add_argument("log", type=Path)
    output = cli.add_mutually_exclusive_group()
    output.add_argument("--write", type=Path)
    output.add_argument("--check", type=Path)
    args = cli.parse_args()
    summary = summarize(args.timings, args.log)
    if args.write:
        with args.write.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(summary, f, indent=2, allow_nan=False)
            f.write("\n")
    if args.check:
        require(
            json.loads(args.check.read_bytes()) == summary,
            "summary differs from observations",
        )
    for r in summary["results"]:
        print(
            r["shape"],
            r["storage_type"],
            r["cpu_median_ms"],
            "ms",
            r["median_paired_cpu_ratio_to_q3_k"],
            "vs Q3_K",
            r["faster_than_q3_k"],
            "of",
            r["n"],
            "faster",
        )
