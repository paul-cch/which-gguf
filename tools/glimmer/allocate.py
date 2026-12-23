"""Choose one ggml format per matrix under a total projector file budget."""

import argparse
import collections
import csv
import math
from pathlib import Path

import numpy as np

# Every fixed tensor is already aligned. convert.cpp checks the actual header size.
FIXED = 18_098_176
HEADER = 65_536
BLOCK_BYTES = {"q3_K": 110, "iq4_xs": 136, "q4_K": 144, "q5_K": 176, "q6_K": 210}


def read_scores(path):
    groups = collections.defaultdict(dict)
    with path.open() as stream:
        for record in csv.DictReader(stream):
            choices = groups[record["name"]]
            kind = record["format"]
            size = int(record["bytes"])
            error = float(record["weighted_error"])
            if (
                kind in choices
                or kind not in BLOCK_BYTES
                or size <= 0
                or size % BLOCK_BYTES[kind]
                or not 0 <= error < math.inf
            ):
                raise ValueError(f"Bad measurement for {record['name']} {kind}")
            choices[kind] = (size, error)
    for name, options in groups.items():
        counts = {size // BLOCK_BYTES[k] for k, (size, _) in options.items()}
        if len(counts) != 1 or options.keys() != BLOCK_BYTES.keys():
            raise ValueError(f"Incomplete or inconsistent measurements for {name}")
    if len(groups) != 303:
        raise ValueError("Expected 303 matrices")
    return groups


def allocate(groups, budget, types):
    """Multiple-choice knapsack, exact for these costs and sampled matrix errors."""
    names = sorted(groups)
    # Reserve at least Q5_K for the final three matrices shared by all image tokens.
    allowed = [
        [k for k in types if not n.startswith("mm.") or k in ("q5_K", "q6_K")]
        for n in names
    ]
    baseline = [groups[n][options[0]][0] for n, options in zip(names, allowed)]
    base = sum(baseline)
    if base > budget:
        raise ValueError("Even the smallest allowed formats exceed the budget")
    extra = [
        [groups[n][k][0] - baseline[i] for k in allowed[i]] for i, n in enumerate(names)
    ]
    unit = math.gcd(*(cost for row in extra for cost in row))
    if unit <= 0 or any(min(row) < 0 for row in extra):
        raise ValueError("Expected options in increasing size order")
    cap = min(budget - base, sum(max(row) for row in extra)) // unit
    if cap > 500_000:
        raise ValueError("Unexpected cost units or budget")

    def loss(name, kind):
        size, error = groups[name][kind]
        return error * math.sqrt(size // BLOCK_BYTES[kind])

    # dp[b] is the minimum sum of errors with at most b extra units so far.
    dp = np.zeros(cap + 1)
    trace = np.zeros((len(names), cap + 1), dtype=np.uint8)
    for i, name in enumerate(names):
        best = dp + loss(name, allowed[i][0])
        for j, kind in enumerate(allowed[i][1:], 1):
            shift = extra[i][j] // unit
            if shift > cap:
                continue
            trial = dp[: cap + 1 - shift] + loss(name, kind)
            choose = trial < best[shift:]
            trace[i, shift:][choose] = j
            np.minimum(best[shift:], trial, out=best[shift:])
        dp = best
    remaining = cap
    selected = {}
    for i in reversed(range(len(names))):
        index = int(trace[i, remaining])
        selected[names[i]] = allowed[i][index]
        remaining -= extra[i][index] // unit
    total = sum(groups[n][k][0] for n, k in selected.items())
    total_loss = math.fsum(loss(n, k) for n, k in selected.items())
    if total != base + (cap - remaining) * unit or not math.isclose(total_loss, dp[-1]):
        raise ValueError("Allocation did not reconstruct")
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bytes", type=int, default=1_000_000_000)
    parser.add_argument("--no-q3", action="store_true")
    args = parser.parse_args()
    groups = read_scores(args.scores)
    types = list(BLOCK_BYTES)[int(args.no_q3) :]
    allocation = allocate(groups, args.bytes - FIXED - HEADER, types)
    parts = collections.Counter()
    with args.output.open("x") as stream:
        for name in sorted(allocation):
            kind = allocation[name]
            parts[kind] += groups[name][kind][0]
            print(name, kind, sep="\t", file=stream)
    print("Maximum file size", sum(parts.values()) + FIXED + HEADER, "bytes")
    print("Quantized bytes", dict(parts))
    print("Matrices", dict(collections.Counter(allocation.values())))


if __name__ == "__main__":
    main()
