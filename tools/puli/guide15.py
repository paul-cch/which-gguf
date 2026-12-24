"""Rebuild the Puli 1.5 CPU guide from checked-in signatures, plans and prompts."""

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
GUIDE = ROOT / "docs" / "loyal-puli-1-5"
GGUF = "e2facde3d545aa7b9bd8fb0ffd5a12373305f22f6480f3cb7f8b26c5d4f8d189"


def table(name):
    with (DATA / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def guide():
    plans = {}
    seen = set()
    for row in table("puli-1.5-memory.csv"):
        cache = row["kv_type"]
        context = int(row["context_tokens"])
        weights, kv, compute = (
            int(row[k]) for k in ("model_bytes", "context_bytes", "compute_bytes")
        )
        if (
            weights + kv + compute != int(row["total_bytes"])
            or (cache, context) in seen
        ):
            raise ValueError("Check memory table")
        seen.add((cache, context))
        # The allocator also ran at 256K. Keep the picker within the advertised limit.
        if context <= 131072:
            plans.setdefault(cache, {})[context] = [weights, kv, compute]
    if seen != {(k, 2**i) for k in ("f16", "q8_0", "q4_0") for i in range(11, 19)}:
        raise ValueError("Missing or unexpected allocation")
    signatures = []
    for row in table("puli-signatures.csv"):
        size = int(row["bytes"])
        digest = row["sha256"]
        if (
            int(row["read_bytes"]) != min(65536, size)
            or len(bytes.fromhex(digest)) != 32
        ):
            raise ValueError("Check signature size")
        signatures.append([size, digest, row["release"], row["layout"], row["kind"]])
    if len(signatures) != 12 or len({t[1] for t in signatures}) != len(signatures):
        raise ValueError("Check identification table")
    batch = json.loads((DATA / "puli-1.5-batch.json").read_bytes())
    compact = json.loads((DATA / "puli-1.5-compact-v0.3.0.json").read_bytes())
    for name, expected in compact["source"].items():
        src = ROOT / "puli-cpu" / "puli_cpu" / name
        if hashlib.sha256(src.read_bytes()).hexdigest() != expected:
            raise ValueError(f"{name} changed since the compact run")
    if batch["model_sha256"] != GGUF or not all(
        c["ended"] and c["nonempty"] for c in batch["cases"]
    ):
        raise ValueError("Check GGUF run")
    if len(compact["cases"]) != 2 or not all(c["matches"] for c in compact["cases"]):
        raise ValueError("Check compact run")
    return {
        "plans": plans,
        "signatures": signatures,
        "gguf": GGUF,
        "checks": {c["case"]: c["matches"] for c in batch["cases"]},
        "seconds": compact["wall_seconds"],
    }


if __name__ == "__main__":
    with (GUIDE / "results.json").open("w") as out:
        json.dump(guide(), out, sort_keys=True, separators=(",", ":"), allow_nan=False)
        out.write("\n")
