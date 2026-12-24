"""Reproduce the b13638 Vulkan plans without downloading or allocating any weights.

Use the Linux launcher in this directory. The supplied binaries and dynamic
libraries run as the invoking user. Only use builds you trust.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import which_gguf_device as device  # noqa: E402

MIB = 2**20
BUDGETS = (0, 1024, 2048, 3072, 4096, 5120, 6144, 8192, 12288, 16384, 24576)
TYPES = ("f16", "q8_0", "q4_0")
CONTEXTS = (2048, 4096, 8192, 16384, 32768, 65536)


def key(build):
    return build["repo"] + ":" + build["quant"]


def sizes(expert_bytes):
    # Avoid offering a cache larger than the combined routed tensors.
    return [n for n in BUDGETS if n * MIB <= expert_bytes]


def templates(wanted):
    """Read the checksummed archive without extracting paths from it."""
    raw = device.bundle(True)
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:xz") as pack:
        first = pack.next()
        if first is None or first.name != "manifest.json" or not first.isfile():
            raise ValueError("Missing template index")
        index = json.load(pack.extractfile(first))
        selected = {key(v): v for v in index["builds"] if key(v) in wanted}
        if selected.keys() != wanted.keys():
            raise ValueError("Check requested builds against the template index")
        parts = {p["template"] for item in selected.values() for p in item["parts"]}
        data = {}
        for member in pack:
            name = member.name.removeprefix("templates/")
            if name not in parts:
                continue
            if not member.isfile() or not 24 <= member.size <= 4 * MIB:
                raise ValueError("Invalid sizing template")
            prefix = pack.extractfile(member).read()
            if hashlib.sha256(prefix).hexdigest() != name or prefix[:4] != b"GGUF":
                raise ValueError("Check template digest")
            data[name] = prefix
        if data.keys() != parts:
            raise ValueError("Missing sizing template")
    return selected, data


def limits():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_AS, (14 << 30, 14 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (240, 260))


def reason(stderr):
    for text, description in (
        (b"cannot run the operation (SET_ROWS)", "SET_ROWS unavailable"),
        (b"cannot run the operation", "Unsupported operation"),
        (b"not supported", "Unsupported setting"),
        (b"Expected a split plan", "No split reported"),
        (b"Cannot plan with a single", "No single device plan"),
        (b"Unidentified buffer", "Unidentified buffer"),
        (b"Expected a mixture", "Missing experts"),
        (b"failed to create", "Context or model unavailable"),
    ):
        if text in stderr:
            return description
    return "Planner stopped"


def measure(program, lib, model, item, kv, budgets, contexts=CONTEXTS):
    args = [program, lib, model, kv, str(min(contexts)), str(max(contexts)), *map(str, budgets)]
    env = {
        k: v for k, v in os.environ.items()
        if not k.startswith(("LLAMA_", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"))
    }
    try:
        p = subprocess.run(
            args, stdin=subprocess.DEVNULL, capture_output=True, timeout=360,
            preexec_fn=limits, env=env,
        )
    except subprocess.TimeoutExpired:
        return {"error": "Timeout", "rows": []}
    lines = p.stdout.decode("ascii").splitlines()
    result = {"rows": []}
    if p.returncode:
        result.update(error=reason(p.stderr), exit=p.returncode)
    if not lines:
        if p.returncode:
            return result
        raise ValueError("No model metadata")
    label, layers, limit, experts, lazy = lines[0].split()
    if label != "model" or int(experts) < 2:
        raise ValueError("Not a mixture of experts")
    result["model"] = list(map(int, (layers, limit, experts, lazy)))
    slots = [(n, cap) for n in contexts if n <= int(limit) for cap in budgets]
    skipped = 0
    for i, line in enumerate(lines[1:]):
        kind, *raw = line.split()
        row = list(map(int, raw))
        if tuple(row[:2]) != slots[i]:
            raise ValueError("Out of order plan")
        if kind == "skip":
            skipped += 1
            continue
        if (kind != "plan" or len(row) != 11 or min(row) < 0 or max(row) > 2**44
                or min(row[2], row[4], row[5]) == 0 or row[-1] > 1 or row[-2] > 1):
            raise ValueError("Check plan fields")
        result["rows"].append(row)
    if skipped:
        result["skipped"] = skipped
    if not p.returncode and len(lines) - 1 != len(slots):
        raise ValueError("Incomplete run")
    return result


def group_id(item, expert_bytes):
    inputs = [
        [p["template"], p["payload_bytes"]] for p in item["parts"]
    ]
    return hashlib.sha256(json.dumps([inputs, sizes(expert_bytes)]).encode()).hexdigest()


def read_builds():
    with (ROOT / "data/moe-builds.csv").open(newline="", encoding="utf-8") as f:
        return {key(row): int(row["expert_bytes"]) for row in csv.DictReader(f)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--planner", required=True, type=Path)
    parser.add_argument("--lib", required=True, type=Path)
    parser.add_argument("--build", default="unsloth/Inkling-2-Mini-GGUF:UD-IQ4_XS")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--kv", choices=TYPES, default="f16")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    wanted = read_builds()
    if not args.all:
        if args.build not in wanted:
            parser.error("Choose a repo:quant from data/moe-builds.csv")
        wanted = {args.build: wanted[args.build]}
    items, data = templates(wanted)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, expert_bytes in wanted.items():
        group = group_id(items[name], expert_bytes)
        path = args.output / f"{group}-{args.kv}.json"
        if path.exists():
            continue
        if shutil.disk_usage(args.output).free < 256 * MIB:
            raise OSError("Allow 256 MiB for temporary files and reports")
        with tempfile.TemporaryDirectory(dir=args.output) as tmp:
            model = device.prepare(Path(tmp), items[name], data)
            value = measure(args.planner.resolve(), args.lib.resolve(), model,
                            items[name], args.kv, sizes(expert_bytes))
        with path.open("x", encoding="utf-8") as f:
            json.dump(value, f, separators=(",", ":"), sort_keys=True)
        print(name, args.kv, len(value["rows"]), value.get("error", "ok"), flush=True)


if __name__ == "__main__":
    main()
