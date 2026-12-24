"""Verify mixed plans against all six Q4_K_M files at 2K with real CPU allocation."""

import argparse
import csv
import os
import subprocess
from pathlib import Path

from inputs import BASE, WORK, pairs, weight
from mixed_results import require

SETTINGS = ("f16", "q8_0:q4_0", "q4_0:q8_0")


def load(binary, path, key):
    p = subprocess.run(
        [
            "prlimit",
            "--as=4294967296",
            "--core=0",
            "--cpu=120",
            "--",
            binary,
            "--load",
            path,
            "2048",
            key,
        ],
        capture_output=True,
        check=True,
        timeout=360,
        stdin=subprocess.DEVNULL,
        env={"PATH": os.defpath, "OMP_NUM_THREADS": "1"},
        text=True,
    )
    meta, line = p.stdout.splitlines()
    kv, n, *sizes = line.split()
    require(
        kv == key and n == "2048" and len(sizes) == 4, "Unexpected context or cache"
    )
    return meta, list(map(int, sizes))


def measure(binary):
    builds = pairs()
    require(len(builds) == 6, "Unexpected cohort")
    for src, by_quant in builds:
        b = by_quant[BASE]
        path = weight(src, b)
        info = " ".join(
            str(b[k])
            for k in (
                "architecture",
                "context_limit",
                "parameters",
                "layers",
                "lazy_bytes",
            )
        )
        sizes = []
        for kv in SETTINGS:
            meta, (model, state, compute, repack) = load(binary, path, kv)
            require(
                meta == info
                and model == b["model_bytes"]
                and repack == b["repacked_bytes"],
                "Model changed",
            )
            k, _, v = kv.partition(":")
            sizes.append(state)
            yield dict(
                repo_id=src["repo"],
                revision=src["revision"],
                quant=BASE,
                file_sha256=b["files"][0]["sha256"],
                context_tokens=2048,
                key_type=k,
                value_type=v or k,
                model_bytes=model,
                context_bytes=state,
                compute_bytes=compute,
                repacked_bytes=repack,
            )
        require(
            sizes[1] == sizes[2] < sizes[0], "Compare actual storage for each cache"
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--binary", type=Path, default=WORK / "planner")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    with args.out.open("x", newline="") as stream:
        for i, row in enumerate(measure(args.binary), 1):
            if i == 1:
                w = csv.DictWriter(stream, row, lineterminator="\n")
                w.writeheader()
            w.writerow(row)
            stream.flush()
            print(
                i,
                row["repo_id"],
                row["key_type"],
                row["value_type"],
                row["context_bytes"],
                flush=True,
            )
