"""Check both packed CPU estimates against the pinned model.

Use the patched llama-fit-params and a trusted planner from this repository.
This only plans allocations. Powered by Neutrino, Fermion Research.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import subprocess as sp
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
import which_gguf_device as planner

HASH = "5fcc2171c2c6ac803b92b3c230434cf41f069fe214894e3435fcc9ada38f795f"
SIZES = [2048, 4096, 8192, 16384, 32768, 65536, 131072]
KV = ["f16", "q8_0", "q4_0"]
MIB = 1024**2


def write(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def exact_rows(buf):
    header, *body = buf.splitlines()
    if header.split()[:2] != ["inkling2_loop", "131072"]:
        raise ValueError("Check the architecture and context limit")
    remain = set(itertools.product(KV, KV, SIZES))
    for line in body:
        mode, *vals = line.split()
        n, model, context, compute, extra = map(int, vals)
        k, _, v = mode.partition(":")
        v = v or k
        if extra or (k, v, n) not in remain or min(model, context, compute) <= 0:
            raise ValueError("Unexpected memory row")
        remain.remove((k, v, n))
        yield {
            "K": k,
            "V": v,
            "tokens": n,
            "model_bytes": model,
            "context_bytes": context,
            "compute_bytes": compute,
            "total_bytes": model + context + compute,
        }
    if remain:
        raise ValueError("Missing context settings")


def measure(binary, gguf, plan):
    rows = []
    for item in plan:
        k, v, n = item["K"], item["V"], item["tokens"]
        args = SimpleNamespace(
            context=n,
            kv=k if v == k else k + "/" + v,
            device="none",
            cpu_moe=False,
            no_kv_offload=False,
        )
        (row,) = planner.probe(binary, gguf, args, "0", no_repack=True)["rows"]
        if (
            row["kind"] != "host"
            or row["model"] != item["model_bytes"] // MIB
            or row["context"] != item["context_bytes"] // MIB
        ):
            raise ValueError(f"{n}, {k}/{v}: planned model or context memory differs")
        if (
            not 0
            <= row["self"] - sum(row[key] for key in ("model", "context", "compute"))
            <= 2
        ):
            raise ValueError("Check rounded totals")
        rows.append(
            {
                "tokens": n,
                "key": k,
                "value": v,
                **{
                    key + "_MiB": row[key]
                    for key in ("model", "context", "compute", "self")
                },
            }
        )
    return rows


def run(args):
    if args.output.exists():
        raise ValueError("Use a new folder for the two CSV files")
    with args.gguf.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024**2), b""):
            h.update(block)
        if h.hexdigest() != HASH:
            raise ValueError("Check the GGUF digest")
    result = sp.run(
        [args.planner, "--chat-contexts-kv", ",".join(map(str, SIZES)), args.gguf],
        stdin=sp.DEVNULL,
        capture_output=True,
        check=True,
        timeout=420,
    )
    plan = list(exact_rows(result.stdout.decode()))
    cli = measure(args.binary, args.gguf, plan)
    args.output.mkdir()
    write(args.output / "cpu-one-output.csv", plan)
    write(args.output / "cpu-fit.csv", cli)
    print(
        "Neutrino-2 by Fermion Research. Compared model and context floors on",
        len(plan),
        "settings.",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("binary", type=Path, help="path to patched llama-fit-params")
    cli.add_argument("planner", type=Path, help="path to the patched C API planner")
    cli.add_argument("gguf", type=Path)
    cli.add_argument("output", type=Path)
    run(cli.parse_args())
