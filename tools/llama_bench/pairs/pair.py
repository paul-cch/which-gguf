"""Match two published llama-bench runs by every recorded control except one."""

from __future__ import annotations

import itertools
from collections import Counter, defaultdict

from sources import MISSING, check

FIXED = (
    "source",
    "date",
    "device",
    "cpu",
    "host_ram_gib",
    "driver",
    "backend",
    "build",
    "threads",
    "batch",
    "ubatch",
    "flash_attention",
    "load_mode",
    "model",
    "params_b",
    "repo",
    "revision",
    "generation",
    "repeats",
)
DIMS = ("depth", "kv", "cpu_moe", "gpu_layers", "quant")
RESULTS = "https://paul-cch.github.io/which-gguf/llama-bench/results/"
COUNTS = {"depth": 972, "quant": 413, "cpu_moe": 172, "gpu_layers": 52, "kv": 52}


def identity(row, names):
    return tuple(row[k] for k in names)


def setting(axis, row):
    value = row[axis]
    if axis == "kv":
        check(value != MISSING, "Never compare an unknown KV format")
        return ("f16", "q8_0", "q4_0").index(value)
    return value


def comparison(axis, a, b):
    check(a[axis] != b[axis])
    check((a["filename"] != b["filename"]) == (axis == "quant"))
    check(a["timings"] == b["timings"])
    key = f"{a['run_id']}.{b['run_id']}"
    return {
        "pair_id": key,
        "change": axis,
        "model": a["model"],
        "params_b": a["params_b"],
        "device": a["device"],
        "a_setting": str(a[axis]),
        "b_setting": str(b[axis]),
        "a_tps": a["tps"],
        "b_tps": b["tps"],
        "change_percent": round(100 * (b["tps"] / a["tps"] - 1), 6),
        "a_sd": a["sd"],
        "b_sd": b["sd"],
        "high_spread": a["high_spread"] or b["high_spread"],
        "a_id": a["run_id"],
        "b_id": b["run_id"],
        "depth": None if axis == "depth" else a["depth"],
        "quant": None if axis == "quant" else a["quant"],
        "kv": None if axis == "kv" else a["kv"],
        "cpu_moe": None if axis == "cpu_moe" else a["cpu_moe"],
        "gpu_layers": None if axis == "gpu_layers" else a["gpu_layers"],
        "generation": a["generation"],
        "backend": a["backend"],
        "build": a["build"],
        "date": a["date"],
        "source": a["source"],
        "timings": a["timings"],
        "view_url": RESULTS + "#" + key,
    }


def comparisons(rows):
    by_control = defaultdict(list)
    for row in rows:
        by_control[identity(row, FIXED)].append(row)
    result = []
    for group in by_control.values():
        check(
            len({identity(x, DIMS) for x in group}) == len(group), "Duplicate setting"
        )
        for changed in DIMS:
            same = tuple(key for key in DIMS if key != changed)
            choices = defaultdict(list)
            for x in group:
                choices[identity(x, same)].append(x)
            for candidates in choices.values():
                if len(candidates) < 2:
                    continue
                ordered = sorted(candidates, key=lambda x, k=changed: setting(k, x))
                result.extend(
                    comparison(changed, a, b)
                    for a, b in itertools.combinations(ordered, 2)
                )
    check(len({x["pair_id"] for x in result}) == len(result))
    return sorted(result, key=lambda x: x["pair_id"])


def verify(rows, pairs):
    """Check all unordered pairs a second way, with no grouping or sort keys."""
    index = {x["run_id"]: x for x in rows}
    check(len(index) == len(rows))
    got = {frozenset((x["a_id"], x["b_id"])): x["change"] for x in pairs}
    check(len(got) == len(pairs))
    for a, b in itertools.combinations(rows, 2):
        if any(a[k] != b[k] for k in FIXED):
            continue
        diff = [k for k in DIMS if a[k] != b[k]]
        check(len(diff) > 0, "Ambiguous setting")
        if len(diff) == 1:
            check(got.pop(frozenset((a["run_id"], b["run_id"])), None) == diff[0])
    check(not got, "Unexpected comparison")
    check(Counter(v["change"] for v in pairs) == COUNTS)
    check(sum(v["timings"] for v in rows) == 114)
    check(len({v["device"] for v in rows}) == 18)
    check(len({v["model"] for v in rows}) == 35)
    check(len({p[k] for p in pairs for k in ("a_id", "b_id")}) == 943)
