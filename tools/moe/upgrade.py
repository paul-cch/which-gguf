"""Reproduce the upgrade comparison from the published Parquet table, without browser code."""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import sys
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
TABLE = ROOT / "data/moe_plans.parquet"
PIN = "673bde956bccc830b0034e8d2bbd39fed0d7794ac7f46ea41bc1d0862d62a7b0"
GIB = 1 << 30
COLUMNS = [
    "repo_id", "quant", "revision", "file_bytes", "context_tokens", "kv",
    "requested_mib", "device_bytes", "host_bytes", "warning",
]
HEADER = COLUMNS[:6] + ["vram_gib", "ram_gib", "add_gib", "zero_device_bytes", "zero_host_bytes"]
HEADER += [f"{case}_{field}" for case in ("now", "ram", "vram") for field in COLUMNS[6:9]]


def load(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != PIN:
        raise ValueError("Expected the Which GGUF v1.7.0 moe_plans.parquet snapshot")
    groups = {}
    for batch in pq.ParquetFile(path).iter_batches(batch_size=8192, columns=COLUMNS):
        for row in batch.to_pylist():
            key = tuple(row[name] for name in COLUMNS[:4])
            windows = groups.setdefault(key, {})
            if row["warning"] is None:
                plans = windows.setdefault((row["context_tokens"], row["kv"]), [])
                plans.append(tuple(row[name] for name in COLUMNS[6:9]))
    if len(groups) != 614:
        raise ValueError("Expected 614 pinned builds")
    return groups


def rows(groups, vram=7, ram=13, add=4, ctx=32768, kv="f16"):
    budgets = [(vram, ram), (vram, ram + add), (vram + add, ram)]
    for key, windows in groups.items():
        available = windows.get((ctx, kv), [])
        zero = next(((dev, host) for req, dev, host in available if not req), (None, None))
        fields = [*key, ctx, kv, str(vram).removesuffix(".0"), str(ram).removesuffix(".0"), add, *zero]
        for gpu, cpu in budgets:
            fits = (plan for plan in available
                    if plan[1] <= math.floor(gpu * GIB) and plan[2] <= math.floor(cpu * GIB))
            fields.extend(max(fits, default=(None, None, None)))
        yield fields


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--vram", type=float, default=7, help="Available GPU memory in GiB")
    parser.add_argument("--ram", type=float, default=13, help="Available system memory in GiB")
    parser.add_argument("--add", type=int, default=4, choices=[1, 2, 4, 8, 12, 16, 24, 32, 64])
    parser.add_argument("--ctx", type=int, default=32768, choices=[2048, 4096, 8192, 16384, 32768, 65536])
    parser.add_argument("--kv", default="f16", choices=["f16", "q8_0", "q4_0"])
    args = parser.parse_args()
    if not all(0 <= n <= 4096 - args.add for n in (args.ram, args.vram)):
        parser.error("Use nonnegative amounts up to 4096 GiB including the increase")
    groups = load(args.table)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(HEADER)
    writer.writerows(rows(groups, args.vram, args.ram, args.add, args.ctx, args.kv))


if __name__ == "__main__":
    main()
