"""Measure server contexts on sparse sizing files. Keep one checkpoint per layout."""

from __future__ import annotations

import csv
import hashlib
import io
import itertools
import json
import os
import subprocess
import tempfile
from pathlib import Path

from snapshot import BIN, device, require, scan, snapshot, write

COUNTS = (
    "context_tokens",
    "draft_max",
    "rollback_rows",
    "model_bytes",
    "target_context_bytes",
    "target_compute_bytes",
    "draft_context_bytes",
    "draft_compute_bytes",
    "shared_compute_bytes",
    "total_bytes",
)
KEYS = ("kv_type", "context_tokens", "draft_max")
FIELDS = ("repo_id", "revision", "quant", "architecture")


def validate(raw, directory):
    reader = csv.DictReader(io.StringIO(raw))
    require(reader.fieldnames == ["kv_type", *COUNTS], "Unexpected columns")
    pending = set(
        itertools.product(
            ("f16", "q8_0", "q4_0"), (2**p for p in range(11, 19)), (0, 1, 2, 4, 8)
        )
    )
    records, plain = [], {}
    for line in reader:
        row = {k: (v if k == "kv_type" else int(v)) for k, v in line.items()}
        key = tuple(row[k] for k in KEYS)
        require(
            key in pending and all(row[k] >= 0 for k in COUNTS),
            "Invalid or duplicate setting",
        )
        pending.remove(key)
        limit = row["draft_max"]
        require(row["rollback_rows"] in (0, limit), "Unexpected rollback limit")
        if not limit:
            plain[key[:2]] = row
        require(key[:2] in plain, "Baseline must precede draft")
        ref = plain[key[:2]]
        added = row["model_bytes"] - ref["model_bytes"]
        require(
            ref["model_bytes"] > 0
            and added == (directory["block_bytes"] if limit else 0),
            "Prediction weight size differs",
        )
        a, b = row["target_compute_bytes"], row["draft_compute_bytes"]
        require(
            a > 0
            and row["target_context_bytes"] > 0
            and bool(b) == bool(limit) == bool(row["draft_context_bytes"]),
            "Missing buffers",
        )
        require(
            row["shared_compute_bytes"] == min(a, b), "Unexpected CPU buffer sharing"
        )
        total = (
            row["model_bytes"]
            + row["target_context_bytes"]
            + row["draft_context_bytes"]
            + max(a, b)
        )
        require(total == row["total_bytes"], "Unexpected total")
        row["overhead_bytes"] = total - ref["total_bytes"]
        records.append(row)
    require(not pending, "Missing plans")
    return records


def measure(build, data, directory, folder):
    parts = [(p["template"], p["payload_bytes"]) for p in build["parts"]]
    name = hashlib.sha256(json.dumps(parts).encode()).hexdigest()
    dest = folder / (name + ".csv")
    if dest.exists():
        return validate(dest.read_text(), directory)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        first = device.prepare(Path(tmp), build, data)
        shards = sorted(Path(tmp).glob("*.gguf"))
        require(shards[0] == first and len(shards) == len(parts), "Incorrect split")
        result = subprocess.run(
            [BIN / "measure", *shards],
            check=False,
            capture_output=True,
            timeout=420,
            text=True,
            env={
                **os.environ,
                "OMP_NUM_THREADS": "1",
                "LLAMA_SHARE_COMPUTE_BUFFERS": "1",
            },
        )
        if result.returncode:
            raise RuntimeError(
                f"Planner exit {result.returncode} after {len(result.stdout.splitlines())} lines. {result.stderr[-220:]}"
            )
        rows = validate(result.stdout, directory)
    scratch = dest.with_suffix(".partial")
    scratch.write_text(result.stdout)
    scratch.replace(dest)
    return rows


def main():
    builds, data = snapshot()
    dirs = list(scan(builds, data))
    targets = [
        (build, d)
        for build, d in zip(builds, dirs, strict=True)
        if d["status"] == "embedded"
    ]
    require(len(targets) == 169, "Unexpected number of embedded blocks")
    first = {}
    for i, (_, d) in enumerate(targets):
        first.setdefault(d["architecture"], i)
    # Exercise all five architectures before moving on to the remaining formats.
    order = list(first.values()) + [
        i for i in range(len(targets)) if i not in first.values()
    ]
    code = hashlib.sha256((BIN / "measure").read_bytes() + Path(__file__).read_bytes())
    for name in ("snapshot.py", "measure.cpp", "directory.h", "contexts.h"):
        code.update(Path(__file__).with_name(name).read_bytes())
    cache = BIN / ("profiles-" + code.hexdigest()[:16])
    cache.mkdir(exist_ok=True, mode=0o700)
    outcomes = {}
    for step, index in enumerate(order, 1):
        build, d = targets[index]
        print(step, "of", len(order), d["repo_id"], d["quant"], flush=True)
        detail = measure(build, data, d, cache)
        outcomes[index] = [{**{k: d[k] for k in FIELDS}, **x} for x in detail]
    rows = [row for i in range(len(order)) for row in outcomes[i]]
    write(rows, BIN / "plans.csv")
    print("Validated", len(rows), "server plans", flush=True)


if __name__ == "__main__":
    main()
