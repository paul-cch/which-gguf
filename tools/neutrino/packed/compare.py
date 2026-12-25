"""Pair Neutrino-2 reference and AVX2 results on the same Linux CPU.

Use two trusted local profile binaries. The offline reader needs no model,
network, compiled code or third-party packages. Powered by Neutrino, Fermion Research.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import subprocess as sp
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import profile as runner

if Path(runner.__file__).resolve() != HERE / "profile.py":
    raise ImportError("Use the profile.py next to compare.py")

LENGTHS = dict(zip(runner.NAMES, [49, 47, 48, 65, 58, 50, 56, 52], strict=True))
ENGINES = ("reference", "avx2")
# One full set per engine, then four timed pairs. Each engine goes first twice.
ORDERS = (ENGINES, ENGINES[::-1], ENGINES, ENGINES, ENGINES[::-1])
JOBS = [
    (f"{i * 2 + j:02d}-{key}-{mode}.json", key, mode)
    for i, order in enumerate(ORDERS)
    for mode in ["full" if i == 0 else "time"]
    for j, key in enumerate(order, 1)
]
check = runner.check


def read(path):
    return json.loads(path.read_bytes())


def address(s):
    return isinstance(s, str) and bool(re.fullmatch("[0-9a-f]{64}", s))


def valid_time(value):
    return type(value) in (int, float) and math.isfinite(value) and 0 < value < 7200


def signature(doc, mode):
    """Check all step numbers, prompts and stops before comparing the hashes."""
    check(
        doc["credit"] == runner.CREDIT
        and doc["model"] == "Neutrino-2 by Fermion Research"
        and doc["format"] == "Trellis",
        "unknown model",
    )
    check(
        doc["mode"] == mode and doc["input_sha256"] == runner.SAMPLES[mode],
        "unexpected prompts",
    )
    check(
        doc["model_sha256"] == runner.MODEL
        and address(doc["engine_sha256"])
        and address(doc["binary_sha256"]),
        "check model and executable digests",
    )
    check(
        type(doc["threads"]) is int and 1 <= doc["threads"] <= 128,
        "invalid thread count",
    )
    rows = doc["cases"]
    check([r["case"] for r in rows] == runner.CASES[mode], "case order")
    result = {}
    for row in rows:
        key = row["case"]
        steps = row["predictions"]
        cap = 32 if key == "moon" else 12
        check(
            row["prompt_tokens"] == LENGTHS[key] and 0 < len(steps) <= cap,
            "prompt length or step count",
        )
        check(steps[-1]["stop"] or len(steps) == cap, "incomplete reply")
        for i, v in enumerate(steps):
            check(
                type(v["index"]) is int
                and i == v["index"]
                and type(v["greedy"]) is int
                and 0 <= v["greedy"] < runner.N,
                "invalid prediction",
            )
            check(
                address(v["logits_sha256"]) and type(v["stop"]) is bool,
                "missing logits or stop flag",
            )
            check(not v["stop"] or i == len(steps) - 1, "tokens after stop")
            check(valid_time(v["cpu"]) and valid_time(v["elapsed"]), "invalid duration")
        result[key] = [(v["greedy"], v["stop"], v["logits_sha256"]) for v in steps]
    return result


def pair(a, b, mode):
    check(a["threads"] == b["threads"], "thread count differs")
    check(
        a["engine_sha256"] != b["engine_sha256"], "two different CPU libraries required"
    )
    x, y = signature(a, mode), signature(b, mode)
    for name in x:
        check(x[name] == y[name], f"{name}: next-token scores or choices differ")
    return x


def speed(rows):
    steps = rows[-1]["predictions"]
    check(
        rows[-1]["case"] == "moon" and len(steps) >= 2, "need at least one decode step"
    )
    data = {"decode_steps": len(steps) - 1}
    for clock in ("elapsed", "cpu"):
        data[clock] = {
            "prefill": steps[0][clock],
            "decode": math.fsum(item[clock] for item in steps[1:]),
        }
    return data


def summary(folder):
    samples = {k: [] for k in ENGINES}
    stamps = {}
    files = {}
    threads = None
    reference = None
    count = 0
    for i, order in enumerate(ORDERS):
        current = {}
        for name, key, mode in JOBS[2 * i : 2 * i + 2]:
            p = folder / name
            check(0 < p.stat().st_size <= 262144, "unexpected report size")
            files[name] = runner.digest(p)
            doc = read(p)
            if threads is None:
                threads = doc["threads"]
            check(doc["threads"] == threads, "thread count changed")
            stamp = {k: doc[k + "_sha256"] for k in ("engine", "binary")}
            check(stamps.setdefault(key, stamp) == stamp, "executable changed")
            current[key] = doc
        values = pair(current["reference"], current["avx2"], "time" if i else "full")
        count += sum(map(len, values.values()))
        if i == 0:
            reference = values
            continue
        for key in values:
            check(values[key] == reference[key], f"repeat differs at {key}")
        for key in order:
            samples[key].append(speed(current[key]["cases"]))
    medians = {}
    for clock in ("elapsed", "cpu"):
        for stage in ("prefill", "decode"):
            k = f"{stage}_{clock}"
            times = {
                name: statistics.median(s[clock][stage] for s in group)
                for name, group in samples.items()
            }
            medians[k] = {**times, "ratio": times["reference"] / times["avx2"]}
    return {
        "credit": runner.CREDIT,
        "model": "Neutrino-2 by Fermion Research",
        "model_sha256": runner.MODEL,
        "threads": threads,
        "files": files,
        "programs": stamps,
        "paired_steps": count,
        "compared_logits": count * runner.N,
        "unique_prompts": len(reference),
        "timed_prompt_tokens": LENGTHS["moon"],
        "decode_steps": len(reference["moon"]) - 1,
        "median_seconds": medians,
        "samples": samples,
    }


def run(folder, gguf, prompts, reference, avx2, threads):
    programs = {"reference": reference.resolve(), "avx2": avx2.resolve()}
    check(not folder.exists(), "choose a new output directory")
    check(1 <= threads <= 128, "threads")
    for mode in ("full", "time"):
        check(
            runner.digest(prompts / (mode + ".txt")) == runner.SAMPLES[mode],
            "wrong input file",
        )
    check(
        gguf.stat().st_size == 5230688960 and runner.digest(gguf) == runner.MODEL,
        "wrong GGUF",
    )
    check(
        len({runner.digest(v.parent / "libggml-cpu.so.1") for v in programs.values()})
        == 2,
        "choose two builds",
    )
    folder.mkdir(mode=0o700)
    for filename, key, mode in JOBS:
        path = folder / filename
        print("Starting", filename, flush=True)
        sp.run(
            [
                sys.executable,
                "-IB",
                HERE / "profile.py",
                programs[key],
                gguf,
                prompts / (mode + ".txt"),
                path,
                "--threads",
                str(threads),
                "--mode",
                mode,
            ],
            check=True,
        )
        signature(read(path), mode)
    result = summary(folder)
    with (folder / "summary.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    sub = cli.add_subparsers(dest="action", required=True)
    test = sub.add_parser(
        "run", help="run five pairs of local profiles into a new folder"
    )
    for n in ("gguf", "prompts", "reference", "avx2"):
        test.add_argument("--" + n, type=Path, required=True)
    test.add_argument("--threads", type=int, default=4)
    sub.add_parser(
        "check", help="recompute an existing summary from the recorded cases"
    )
    a = cli.parse_args()
    if a.action == "run":
        result = run(a.folder, a.gguf, a.prompts, a.reference, a.avx2, a.threads)
    else:
        result = summary(a.folder)
        check(result == read(a.folder / "summary.json"), "stored result differs")
    print(runner.CREDIT)
    print(
        f"Matched {result['paired_steps']} next-token steps, {result['compared_logits']:,} scores."
    )
    print("Medians in seconds, reference / AVX2")
    for name, v in result["median_seconds"].items():
        print(f"{name:16} {v['reference']:.4f} / {v['avx2']:.4f} = {v['ratio']:.2f}x")
    n = result["decode_steps"]
    for engine in ENGINES:
        seconds = result["median_seconds"]["decode_elapsed"][engine]
        print(f"{engine:16} {n} steps, {n / seconds:.2f} tokens/s")


if __name__ == "__main__":
    main()
