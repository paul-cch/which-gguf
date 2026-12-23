"""Compare llama-fit-params --fit-print with the full no_alloc CPU breakdown."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

from collect import MIB, ROOT, WORK, prepare

BINARY = WORK / "build/bin/llama-fit-params"
FIELDS = ["repo_id", "revision", "quant", "host_model_mib", "host_context_mib",
          "host_compute_mib", "model_bytes", "repacked_bytes", "context_bytes", "compute_bytes"]


def measure(path, ctx, kv, *, repack=True, binary=BINARY):
    args = [
        "prlimit", f"--as={4096 * MIB}", "--cpu=60", "--core=0", "--", str(binary),
        "--offline", "--fit-print", "on", "-dev", "none", "-ngl", "0", "-m", str(path),
        "-c", str(ctx), "-ctk", kv, "-ctv", kv, "-fa", "on", "-b", "512", "-ub", "128",
        "-t", "2", "--repack" if repack else "--no-repack",
    ]
    reply = subprocess.run(
        args, check=True, capture_output=True, text=True,
        timeout=90, env={**os.environ, "OMP_NUM_THREADS": "2"},
    )
    printed = re.fullmatch(r"Host\s+(\d+)\s+(\d+)\s+(\d+)\s*", reply.stdout)
    if not printed:
        raise ValueError("Unexpected device list or output format")
    return [int(n) for n in printed.groups()]


def read_fit(source, build):
    if not all((WORK / "headers" / f["sha256"]).is_file() for f in build["files"]):
        raise FileNotFoundError("Run the full collector first")
    with tempfile.TemporaryDirectory(dir=WORK) as dest:
        file = prepare(source, build, Path(dest))
        return measure(file, 2048, "f16")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    catalog = (ROOT / "docs/catalog.json").read_bytes()
    index = json.loads(catalog)
    digest = hashlib.sha256(catalog + BINARY.read_bytes()).hexdigest()
    directory = WORK / "fit-print" / digest
    directory.mkdir(exist_ok=True, parents=True)
    seen = set()
    rows = []
    for source in index["sources"]:
        for v in source["variants"]:
            sha = hashlib.sha256("".join(f["sha256"] for f in v["files"]).encode()).hexdigest()
            cache = directory / (sha + ".json")
            if not cache.is_file():
                values = read_fit(source, v)
                temp = cache.with_suffix(".tmp")
                temp.write_text(json.dumps(values))
                temp.replace(cache)
            measured = json.loads(cache.read_text())
            state, compute = index["profiles"][v["profile"]]["f16"]["2048"]
            total, repacked = v["model_bytes"], v["repacked_bytes"]
            # The CLI independently floors each output column to a whole MiB.
            expected = [(total - repacked) // MIB, state // MIB, compute // MIB]
            if measured != expected:
                raise ValueError(f"{source['repo']} {v['quant']} has {measured}, expected {expected}")
            seen.add(sha)
            rows.append([source["repo"], source["revision"], v["quant"], *measured,
                         total, repacked, state, compute])
            if len(rows) % 200 == 0:
                print(len(rows), "checked", flush=True)
    with args.output.open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(rows)
    print(len(rows), "builds,", len(seen), "distinct file sets,", sum(r[7] > 0 for r in rows),
          "with a CPU_REPACK buffer")


if __name__ == "__main__":
    main()
