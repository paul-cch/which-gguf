"""Reproduce the four standard Loyal Puli 1.5 GGUF plans from bounded headers."""

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import collect
from check_fit_print import measure

REPO = "LoyalAI/Loyal-Puli-1.5-30B-GGUF"
REV = "1942c4667ec1ac4ba2c64513739f3b99390ab983"
FORMATS = ["Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0", "TQ1_G"]
FIELDS = [
    "quant",
    "kv_type",
    "context_tokens",
    "model_bytes",
    "context_bytes",
    "compute_bytes",
    "repacked_subset_bytes",
    "total_bytes",
]


def checked_source():
    source = json.loads((ROOT / "data/puli-1.5-loyal.json").read_bytes())
    if (source["repo"], source["revision"]) != (REPO, REV):
        raise ValueError("Check the pinned Loyal repository")
    if [row["kind"] for row in source["files"]] != FORMATS:
        raise ValueError("Check the pinned GGUF list")
    for row in source["files"]:
        if (
            row["path"] != f"Loyal-Puli-1.5-30B-{row['kind']}.gguf"
            or not re.fullmatch(r"[a-f0-9]{64}", row["sha256"])
            or row["context"] != 131072
            or not 7_000_000_000 <= row["bytes"] <= 30_000_000_000
        ):
            raise ValueError("Unexpected file metadata")
    return source


def check_prefix(part, data):
    key = b"muse-glimmer.context_length"
    tag = struct.pack("<Q", len(key)) + key + struct.pack("<I", 4)
    if (
        len(data) != 65536
        or data[:8] != b"GGUF\x03\0\0\0"
        or hashlib.sha256(data).hexdigest() != part["prefix_sha256"]
        or data.count(tag) != 1
        or struct.unpack_from("<I", data, data.index(tag) + len(tag))[0]
        != part["context"]
    ):
        raise ValueError("Unexpected GGUF prefix or context length")


def plan(source, item, cli):
    header = collect.fetch_header(source, item, max_prefix=16 * collect.MIB)
    with header.open("rb") as f:
        check_prefix(item, f.read(65536))
    with tempfile.TemporaryDirectory(dir=collect.WORK) as d:
        path = collect.prepare(source, {"files": [item]}, Path(d))
        if path.stat().st_blocks * 512 > 17 * collect.MIB:
            raise OSError("Use a filesystem that supports sparse files")
        report = collect.parse_plan(
            subprocess.run(
                collect.command(path),
                check=True,
                capture_output=True,
                text=True,
                timeout=100,
            ).stdout
        )
        if (
            report["architecture"] != "muse-glimmer"
            or report["context_limit"] != item["context"]
            or report["layers"] != 52
            or report["parameters"] != 27_854_794_240
            or report["lazy_bytes"]
            or {(row[0], row[1]) for row in report["plans"]}
            != {(k, 2**i) for k in ("f16", "q8_0", "q4_0") for i in range(11, 18)}
        ):
            raise ValueError("Unexpected model or coverage")
        rows = []
        for cache, n, weights, state, compute, repack in report["plans"]:
            if cli:
                measured = measure(path, n, cache, repack=False, binary=cli)
                if measured != [v // collect.MIB for v in (weights, state, compute)]:
                    raise ValueError(
                        f"Different CLI plan for {item['kind']} {cache} {n}: {measured}"
                    )
            rows.append(
                (
                    item["kind"],
                    cache,
                    n,
                    weights,
                    state,
                    compute,
                    repack,
                    weights + state + compute,
                )
            )
        return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--fit-params", type=Path, help="Also check each row with llama-fit-params"
    )
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a new CSV path")
    source = checked_source()
    (collect.WORK / "headers").mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(collect.WORK).free < 256 * collect.MIB:
        p.error("Allow 256 MiB of free disk for GGUF headers and a sparse file")
    # Detect a volume that allocates zero-filled holes before extending a header.
    with tempfile.TemporaryFile(dir=collect.WORK) as probe:
        probe.truncate(8 * collect.MIB)
        if os.fstat(probe.fileno()).st_blocks * 512 >= collect.MIB:
            p.error("Put WORKDIR on a filesystem that supports sparse files")
    print("Powered by Loyal Puli 1.5 by Loyal (https://loyal.ai).", flush=True)
    rows = []
    for item in source["files"]:
        if item["kind"] == "TQ1_G":
            # Requires Loyal's patch. Check the context field but do not load this file.
            url = f"{collect.HUB}/{REPO}/resolve/{REV}/{item['path']}"
            with collect.SESSION.get(
                url,
                stream=True,
                headers={"Range": "bytes=0-65535", "Accept-Encoding": "identity"},
                timeout=(15, 45),
            ) as resp:
                if (
                    resp.status_code != 206
                    or resp.headers.get("Content-Range")
                    != f"bytes 0-65535/{item['bytes']}"
                ):
                    raise ValueError("Expected a bounded range for TQ1_G")
                check_prefix(item, resp.raw.read(65537))
            continue
        group = plan(source, item, args.fit_params)
        print(item["kind"], len(group), "plans", flush=True)
        rows.extend(group)
    with args.out.open("x", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(rows)


if __name__ == "__main__":
    main()
