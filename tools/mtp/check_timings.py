"""Recompute the benchmark from the CSV using exact rational durations.

This checker does not import the runner or start a model. Use --loyal to
require the released experiment's settings and the three pinned model files.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from statistics import median

KINDS = ("list", "code", "prose", "data", "rewrite") * 2
LOYAL = ["off", "embedded-1", "embedded-2", "embedded-4", "separate-2"]
SHA = {
    "embedded": ["e0bd18e63f0930f6714c7443fc4784244367e18b1cc11a4292220f566ae2d205"],
    "draft": ["98a72f16e648f77e15b3dcfc7828702e2211f05b95777cb27dc85cb87e621db4"],
    "plain": ["a1affbb388bcb199bb728271bf091f2bc1dba11fe6da183c06ccc01dcb0a3b1f"],
}
PROMPTS = "07960112f07c80c5252cd1a86856cff2c795eafea3c518fe45682b661eab0ad7"
SCRIPT = "d4a2a7f85f72195cb6f5006e0a5c5283f0b3b2039d87fdfc8f34dcbdfc902d38"
SERVER = "70ed81e32ded506c82d4a8681719333684382f4cc65d6d5c8a459663d8871357"


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def parse(row):
    integers = (
        "round",
        "slot",
        "position",
        "prompt",
        "accepted",
        "cache_n",
        "draft",
        "generated",
        "peak_kib",
        "prompt_n",
    )
    durations = ("prompt_ms", "decode_ms", "request_ms")
    hashes = ("prompt_sha256", "tokens_sha256")
    check(
        set(row) == {*integers, *durations, *hashes, "mode", "kind", "stop"},
        "Bad columns",
    )
    for k in integers:
        row[k] = int(row[k])
    for k in durations:
        row[k] = Fraction(row[k])
        check(row[k] > 0, "Invalid duration")
    for k in hashes:
        check(re.fullmatch(r"[a-f0-9]{64}", row[k]), "Invalid digest")
    check(
        0 <= row["accepted"] <= row["draft"]
        and row["cache_n"] == 0
        and 1 < row["generated"] <= 64
        and row["prompt_n"] > 0
        and row["peak_kib"] > 0
        and row["stop"] in ("eos", "limit", "word")
        and (row["mode"] != "off" or row["draft"] == 0),
        "Invalid token counts or server memory",
    )
    return row


def verify_layout(rows, settings, loyal):
    modes = settings["modes"]
    check(
        modes in (LOYAL, LOYAL[:4], ["off", "separate-1", "separate-2", "separate-4"])
        and settings["schema"] == 1
        and settings["ctx"] == 2048
        and settings["kv"] == "f16"
        and settings["seed"] == 44
        and settings["temperature"] == 0
        and settings["max_tokens"] == 64
        and settings["warmup_tokens"] == 12
        and settings["prompts_sha256"] == PROMPTS
        and type(settings["quick"]) is bool,
        "Unexpected benchmark settings",
    )
    if loyal:
        check(
            modes == LOYAL
            and not settings["quick"]
            and settings["threads"] == 4
            and settings["gguf_sha256"] == SHA
            and settings["server_sha256"] == SERVER
            and settings["program_sha256"] == [SCRIPT],
            "Different Loyal setup",
        )
    n = len(modes)
    rounds = 1 if settings["quick"] else 2 * n
    check(len(rows) == rounds * n * 2, "Missing or extra measurements")
    ordered = sorted(rows, key=lambda x: (x["round"], x["slot"], x["position"]))
    position_counts, transitions = Counter(), Counter()
    seen = {}
    for i in range(rounds):
        group = ordered[i * 2 * n : (i + 1) * 2 * n]
        sequence = [r["mode"] for r in group[::2]]
        check(set(sequence) == set(modes), "Repeated or missing condition")
        transitions.update(pairwise(sequence))
        for index, r in enumerate(group):
            slot, pos = divmod(index, 2)
            offset = pos if i < n else 1 - pos
            prompt = pos if settings["quick"] else i % n + offset * n
            check(
                (r["round"], r["slot"], r["position"]) == (i + 1, slot + 1, pos + 1)
                and r["mode"] == sequence[slot]
                and r["prompt"] == prompt
                and r["kind"] == KINDS[prompt],
                "Unexpected trial order",
            )
            key = (r["prompt_sha256"], r["prompt_n"])
            check(seen.setdefault(prompt, key) == key, "Different rendered prompts")
            position_counts[r["mode"], slot] += 1
        # Independently express the fixed order using alternating displacements.
        expected = [modes[(i + j) % n] for j in (0, 1, -1, 2, -2)[:n]]
        check(
            sequence == (expected if i < n else expected[::-1]), "Unbalanced sequence"
        )
    if rounds > 1:
        check(
            len(position_counts) == n * n and set(position_counts.values()) == {4},
            "Position balance",
        )
        check(
            len(transitions) == n * (n - 1) and set(transitions.values()) == {2},
            "Order balance",
        )


def rate(rows):
    return sum((r["generated"] - 1) * 1000 for r in rows) / sum(
        r["decode_ms"] for r in rows
    )


def compare_report(actual, expected):
    if isinstance(expected, dict):
        check(
            isinstance(actual, dict) and actual.keys() == expected.keys(),
            "Schema mismatch",
        )
        for key, value in expected.items():
            compare_report(actual[key], value)
    elif isinstance(expected, list):
        check(
            isinstance(actual, list) and len(actual) == len(expected),
            "Wrong prompt count",
        )
        for a, b in zip(actual, expected, strict=True):
            compare_report(a, b)
    elif isinstance(expected, Fraction):
        check(
            type(actual) in (float, int)
            and math.isclose(actual, float(expected), rel_tol=2e-12),
            "Timing mismatch",
        )
    else:
        check(
            type(expected) is type(actual) and expected == actual,
            "Inconsistent report value",
        )


def recalculate(rows, mode):
    baseline = {(r["round"], r["prompt"]): r for r in rows if r["mode"] == "off"}
    trials = [r for r in rows if r["mode"] == mode]
    groups = defaultdict(list)
    for r in trials:
        groups[r["prompt"]].append(r)
    detail = []
    for i in sorted(groups):
        arm = groups[i]
        ref = [baseline[r["round"], i] for r in arm]
        matched = sum(
            x["tokens_sha256"] == y["tokens_sha256"]
            for x, y in zip(arm, ref, strict=True)
        )
        detail.append(
            {
                "kind": KINDS[i],
                "prompt": i,
                "runs": len(arm),
                "identical": matched,
                "decode_tps": rate(arm),
                "decode_ratio": rate(arm) / rate(ref),
                "wall_ratio": sum(r["request_ms"] for r in ref)
                / sum(r["request_ms"] for r in arm),
            }
        )
    proposed = sum(r["draft"] for r in trials)
    accepted = sum(r["accepted"] for r in trials)
    matches = [r["decode_ratio"] for r in detail if r["identical"] == r["runs"]]
    return {
        "runs": len(trials),
        "generated": sum(r["generated"] for r in trials),
        "proposed": proposed,
        "accepted": accepted,
        "acceptance": Fraction(accepted, proposed) if proposed else None,
        "peak_kib": max(r["peak_kib"] for r in trials),
        "decode_tps": rate(trials),
        "median_decode_ratio": median(r["decode_ratio"] for r in detail),
        "median_wall_ratio": median(r["wall_ratio"] for r in detail),
        "matched_median_decode_ratio": median(matches) if matches else None,
        "matched_prompts": len(matches),
        "identical": sum(r["identical"] for r in detail),
        "faster_prompts": sum(r["decode_ratio"] > 1 for r in detail),
        "per_prompt": detail,
    }


def verify(timings, results, loyal=False):
    report = json.loads(results.read_bytes())
    with timings.open() as f:
        rows = [parse(r) for r in csv.DictReader(f)]
    config = report["settings"]
    verify_layout(rows, config, loyal)
    modes = {k: recalculate(rows, k) for k in config["modes"]}
    compare_report(report["modes"], modes)
    return report["modes"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("timings", type=Path)
    cli.add_argument("results", type=Path)
    cli.add_argument("--loyal", action="store_true")
    args = cli.parse_args()
    for mode, r in verify(args.timings, args.results, args.loyal).items():
        print(
            f"{mode:12} {r['runs']:2} runs, median decode ratio {r['median_decode_ratio']:.4f}, "
            f"median request ratio {r['median_wall_ratio']:.4f}, {r['identical']} identical"
        )
