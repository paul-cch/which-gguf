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


def memory(rows, end):
    plans = {}
    seen = set()
    for row in rows:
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
    if seen != {(k, 2**i) for k in ("f16", "q8_0", "q4_0") for i in range(11, end)}:
        raise ValueError("Missing or unexpected allocation")
    return plans


def ternary_plans():
    folder = Path(__file__).resolve().parent / "ternary"
    plans = {}
    types = ("f16", "q8_0", "q4_0")
    with (folder / "memory.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key, value = row["key"], row["value"]
            kv = key if key == value else f"{key}:{value}"
            ctx = int(row["positions"])
            triple = [
                int(row[k])
                for k in ("model_bytes", "context_bytes", "chat_compute_bytes")
            ]
            if (
                key not in types
                or value not in types
                or min(triple) <= 0
                or sum(triple) != int(row["chat_total_bytes"])
                or ctx in plans.get(kv, {})
            ):
                raise ValueError("Check the TQ1_G CPU plan")
            plans.setdefault(kv, {})[ctx] = triple
    if len(plans) != 9 or any(
        set(rows) != {2**i for i in range(11, 18)} for rows in plans.values()
    ):
        raise ValueError("Check TQ1_G coverage")
    return plans


def guide():
    plans = memory(table("puli-1.5-memory.csv"), 19)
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
    if len(signatures) != 18 or len({(t[0], t[1]) for t in signatures}) != len(
        signatures
    ):
        raise ValueError("Check identification table")
    source = json.loads((DATA / "puli-1.5-loyal.json").read_bytes())
    rows = table("puli-1.5-loyal-memory.csv")
    formats = ("Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0")
    if len(rows) != 84 or {f["kind"] for f in source["files"]} != {*formats, "TQ1_G"}:
        raise ValueError("Check standard GGUF coverage")
    official = {}
    for item in source["files"]:
        kind = item["kind"]
        n = item["bytes"]
        if (
            [n, item["prefix_sha256"], "1.5", "loyal", kind] not in signatures
            or len(bytes.fromhex(item["sha256"])) != 32
            or item["context"] != 131072
        ):
            raise ValueError("Check Loyal file signatures")
        if kind in formats:
            report = memory([x for x in rows if x["quant"] == kind], 18)
        else:
            report = ternary_plans()
        if any(
            not n - 17 * 2**20 < value[0] < n
            for series in report.values()
            for value in series.values()
        ):
            raise ValueError("Unexpected tensor size")
        official[kind] = {"bytes": n, "sha256": item["sha256"], "plans": report}
    batch = json.loads((DATA / "puli-1.5-batch.json").read_bytes())
    compact = json.loads((DATA / "puli-1.5-compact-v0.3.1.json").read_bytes())
    if (
        compact["version"] != "0.3.1"
        or compact["release"] != "0a1513241ed08e53fcc3e6695f7bb0b69249c4a4"
    ):
        raise ValueError("Check the verified CPU package and model snapshot")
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
        "official": official,
        "revision": source["revision"],
        "installer": hashlib.sha256(
            (Path(__file__).resolve().parent / "ternary" / "setup_puli.py").read_bytes()
        ).hexdigest(),
        "signatures": signatures,
        "gguf": GGUF,
        "checks": {c["case"]: c["matches"] for c in batch["cases"]},
        "seconds": compact["wall_seconds"],
    }


if __name__ == "__main__":
    with (GUIDE / "results.json").open("w") as out:
        json.dump(guide(), out, sort_keys=True, separators=(",", ":"), allow_nan=False)
        out.write("\n")
