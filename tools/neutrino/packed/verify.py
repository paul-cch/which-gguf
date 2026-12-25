"""Recheck both Neutrino-2 CPU reports from local files, without the model.

Supply --gguf to check the entire packed file, including padding and all
1,051 individual tensor digests. Powered by Neutrino, Fermion Research.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import profile as runner

import chat
import repeat_copy

DATA = HERE.parents[2] / "data/neutrino-2"
PACKED = DATA / "packed"
check = runner.check


def read(path):
    return json.loads(path.read_bytes())


def conversion(path=None):
    doc = read(PACKED / "conversion.json")
    pins = read(HERE.parent / "pinned.json")
    records = doc["records"]
    check(
        doc["model_sha256"] == pins["weights"]["sha256"]
        and doc["source"] == pins["revision"]
        and doc["script_sha256"] == runner.digest(HERE.parent / "pack.py")
        and doc["sha256"] == runner.MODEL
        and doc["size"] == 5230688960,
        "Check the source, converter and model digests.",
    )
    check(
        len({r["name"] for r in records}) == len(records) == doc["tensors"] == 1051,
        "Tensor count or repeated name",
    )
    expected = {
        f"blk.{layer}.ffn_{part}_exps.tb_data"
        for layer in range(24)
        for part in ("gate_up", "down")
    }
    experts = {
        r["name"]: r["chunks"] for r in records if r["name"].endswith(".tb_data")
    }
    check(
        experts == dict.fromkeys(expected, 128),
        "Expected two groups of 128 experts per block",
    )
    position = 12_023_168
    for row in records:
        check(
            row["offset"] == position
            and row["bytes"] > 0
            and re.fullmatch("[a-f0-9]{64}", row["sha256"]),
            "Wrong offset, size or digest format",
        )
        position += row["bytes"] + (-row["bytes"] % 32)
    check(doc["size"] == position, "Tensor lengths do not account for the file")
    print("Manifest covers 1,051 tensors, including 6,144 packed expert matrices.")
    if path is None:
        return
    check(path.stat().st_size == doc["size"], "Unexpected file size")
    h = hashlib.sha256()
    with path.open("rb") as f:

        def part(n):
            data = f.read(n)
            check(len(data) == n, "Unexpected end of GGUF")
            h.update(data)
            return data

        check(
            hashlib.sha256(part(records[0]["offset"])).hexdigest()
            == doc["header_sha256"],
            "Header differs",
        )
        for row in records:
            chunk = hashlib.sha256()
            remaining = row["bytes"]
            while remaining:
                data = part(min(2**20, remaining))
                chunk.update(data)
                remaining -= len(data)
            check(chunk.hexdigest() == row["sha256"], f"Check {row['name']}")
            check(not any(part(-row["bytes"] % 32)), "Padding differs")
        check(not f.read(1) and h.hexdigest() == runner.MODEL, "GGUF digest differs")
    print("Header, every tensor, padding and full file match.")


def answers():
    stock = read(DATA / "direct.json")
    packed = read(PACKED / "chat.json")
    check(
        stock["template_and_ids_match"]
        and packed["template_and_ids_match"]
        and packed["model_sha256"] == runner.MODEL
        and packed["references_sha256"]
        == runner.digest(HERE.parent / "references.json"),
        "Prompt or model identity",
    )
    for name, report in (("Trellis", packed), ("Q5_0", stock)):
        summary = chat.summarize(report["results"])
        if name == "Trellis":
            check(summary == packed["summary"], "Unexpected summary")
        print(name, summary)


def paired(doc):
    check(
        doc["model_sha256"] == runner.MODEL
        and doc["vocabulary"] == runner.N
        and doc["threads"] == 2
        and set(doc["cases"]) == {"add", "copy"},
        "Check model, prompts, vocabulary or threads",
    )
    total = 0
    for name, n in (("add", 3), ("copy", 12)):
        case = doc["cases"][name]
        engines = case["programs"]
        check(
            case["equal_steps"] == n
            and case["equal_values"] == n * runner.N
            and case["prompt_tokens"] == (49 if name == "add" else 48),
            "Check lengths",
        )
        for engine in ("reference", "avx2"):
            run = engines[engine]
            seq = run["steps"]
            size = 32 if name == "copy" and engine == "avx2" else n
            expected = (
                runner.SAMPLES["short"] if name == "add" else repeat_copy.CAPS[size]
            )
            check(
                run["input_sha256"] == expected and len(seq) == size, "Incomplete case"
            )
            for j, v in enumerate(seq):
                check(
                    v["index"] == j
                    and 0 <= v["greedy"] < runner.N
                    and v["stop"] is (name == "add" and j == 2)
                    and re.fullmatch("[a-f0-9]{64}", v["logits_sha256"]),
                    "Bad step",
                )
        a, b = engines["reference"], engines["avx2"]
        check(
            a["cpu_library_sha256"] != b["cpu_library_sha256"]
            and a["profile_sha256"] == b["profile_sha256"]
            and a["steps"] == b["steps"][:n],
            f"Different scores or invalid pair in {name}",
        )
        total += n
    check(
        total == doc["paired_steps"] and total * runner.N == doc["compared_logits"],
        "Count differs",
    )
    print(
        f"Paired vector digests match at {total} steps ({total * runner.N:,} scores)."
    )


def kernels():
    for name, method, sizes, dims, count in (
        ("trellis", "fused_s", range(4, 9), (None,), 32768),
        ("nf", "avx2_s", range(3, 6), (64, 128), 262144),
    ):
        with (PACKED / (name + ".csv")).open(newline="") as f:
            rows = list(csv.DictReader(f))
        ratios = []
        for i, group in itertools.product(sizes, dims):
            subset = [
                x
                for x in rows
                if x.get("rate", x.get("bits")) == str(i)
                and (group is None or x["group"] == str(group))
            ]
            check(
                len(subset) == 3 and all(int(x["rows"]) == count for x in subset),
                "Check synthetic sample count",
            )
            times = []
            for key in ("scalar_s", method):
                values = [float(x[key]) for x in subset]
                check(all(math.isfinite(x) and x > 0 for x in values), "Invalid timing")
                times.append(statistics.median(values))
            ratios.append(times[0] / times[1])
        check(len(rows) == len(ratios) * 3, "Unexpected measurements")
        print(
            f"{name} synthetic scalar/AVX2 CPU time {min(ratios):.2f}–{max(ratios):.2f}x"
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gguf", type=Path)
    opts = cli.parse_args()
    print("Neutrino-2 by Fermion Research")
    print(runner.CREDIT)
    conversion(opts.gguf)
    answers()
    paired(read(PACKED / "paired.json"))
    kernels()
