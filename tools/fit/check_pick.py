"""Recheck the recorded placement searches and server buffers. Uses no network or model files."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import which_gguf_pick as picker  # noqa: E402


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(name):
    return json.loads((ROOT / "data" / name).read_bytes())


def placement(case):
    full, search = case["full"], case["search"]
    all_rows = full["runs"]
    n = len(all_rows)
    require(
        [r["gpu_layers"] for r in all_rows] == list(map(str, range(n))),
        "Missing layer count",
    )
    for field in ("context_tokens", "kv_type", "kv_offload", "cpu_moe", "no_repack"):
        require(full.get(field) == search.get(field), "Changed test conditions")
    # Independent exhaustive ranking. Each reported row discards up to one MiB.
    ram, vram = case["ram_mib"], case["vram_mib"]
    scores = []
    for i, run in enumerate(all_rows):
        (gpu,) = [r for r in run["rows"] if r["kind"] == "device"]
        host = [r for r in run["rows"] if r["kind"] != "device"]
        require(gpu["name"] == "Vulkan0" and host, "Incorrect reference pools")
        require(
            all(r["name"] in ("Host", "CPU_REPACK") for r in host),
            "Unknown host buffer",
        )
        host_gap = max(0, sum(r["self"] + 1 for r in host) - ram)
        gpu_gap = max(0, gpu["self"] + 1 - vram)
        scores.append((host_gap + gpu_gap, -i))
    gap, negative = min(scores)
    stop = 0 if gap else -negative
    expected = all_rows[stop:-1] + [dict(all_rows[-1], gpu_layers="all")]
    require(search["runs"] == expected, "Search skipped or changed a plan")
    budget = picker.Budget("Vulkan0", ram, vram, False, False)
    for result in (full, search):
        found = result["selection"]
        selected = result["runs"][found["index"]]
        index = (
            n - 1 if selected["gpu_layers"] == "all" else int(selected["gpu_layers"])
        )
        require(
            index == -negative and bool(gap) == (found["state"] == "over"),
            "Unexpected choice",
        )
        require(("server" in found) == (gap == 0), "Unexpected server command")
        replay = picker.select(result, budget)
        require(
            all(found[k] == v for k, v in replay.items() if k != "server"),
            "Selection changed",
        )
        if not gap:
            require(found["server"][3:] == replay["server"][3:], "Server flags changed")
            if result["source"] == "template":
                require(
                    case["build"]["revision"] in found["download"], "Wrong revision"
                )
    if case["build"]["repo"] == "unsloth/Muse-Glimmer-1.5-30B-GGUF":
        require(
            read("glimmer-pick.json")
            == {k: v for k, v in full.items() if k != "selection"},
            "Viewer sample differs from the full sweep",
        )
    return n, len(expected), int(not gap)


def totals(rows, limit):
    def as_mib(row):
        sizes = [row[k + "_bytes"] for k in ("model", "context", "compute")]
        return [row["buffer"], *(size >> 20 for size in sizes), sum(sizes) >> 20]

    return [as_mib(r) for r in rows if r["max_outputs"] == r["max_per_seq"] == limit]


def actual(rows):
    return [
        [r[k] for k in ("name", "model", "context", "compute", "self")] for r in rows
    ]


def compare_outputs(reports):
    digest = hashlib.sha256((HERE / "outputs.cpp").read_bytes()).hexdigest()
    require(digest == reports["cpp_sha256"], "Output control source changed")
    names = set()
    for case in reports["cases"]:
        names.add(case["case"])
        require(
            case["generated_tokens"] == 8 and case["prompt_tokens"] == 5,
            "Completion missing",
        )
        plan, server = actual(case["planner_mib"]), actual(case["server_mib"])
        require(
            plan == totals(case["no_alloc"], 0),
            "Planner and no-allocation control disagree",
        )
        require(
            server == totals(case["with_weights"], 1),
            "Server and loaded control disagree",
        )
        require(
            [r[:3] for r in plan] == [r[:3] for r in server],
            "Weights or context changed",
        )
        require(plan != server, "Expected a compute difference")
    require(len(names) == len(reports["cases"]) == 4, "Expected four starts")


def main():
    grid = read("fit-picker.json")
    reports = read("fit-servers.json")
    require(
        grid["llama_cpp"] == reports["llama_cpp"]
        and grid["tool_sha256"] == reports["tool_sha256"],
        "Mismatched builds",
    )
    counts = [placement(case) for case in grid["cases"]]
    require(
        tuple(map(sum, zip(*counts, strict=True))) == (379, 142, 7)
        and len(counts) == 9,
        "Incomplete grid",
    )
    compare_outputs(reports)
    print(
        "All 9 searches agree with 379 exhaustive plans. 142 plans checked during search."
    )
    print("All 4 server reports match the control with weights loaded and one output.")


if __name__ == "__main__":
    main()
