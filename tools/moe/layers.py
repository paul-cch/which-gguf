"""Record the routed tensors and planned buffers for Qwen4 35B at each -ncmoe value."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import measure as m

SUFFIX = "/Qwen4-35B-A3B-GGUF"
PARTS = ("gate", "up", "down")
WINDOWS = m.CONTEXTS + (131072,)
SETTINGS = [(k, c) for k in m.TYPES for c in WINDOWS]
COUNTS = tuple(range(41))


def selected():
    return {k: v for k, v in m.read_builds().items() if k.split(":")[0].endswith(SUFFIX)}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def filename(key):
    return digest(key.encode("ascii")) + ".json"


def parse(raw, counts):
    """Read each zero-sized buffer, then all context measurements for that mapping."""
    lines = iter(raw.decode("ascii").splitlines())
    weights, plans = [], []
    for n in counts:
        mapping = []
        current = []
        for i in range(40):
            for part in PARTS:
                label, setting, block, projection, kind, size, where = next(lines).split()
                if (label, setting, block, projection) != ("weight", str(n), str(i), part):
                    raise ValueError("Unexpected tensor order")
                if not 0 < int(size) < 2**35 or where not in ("host", "device"):
                    raise ValueError("Bad size or location")
                if i < n and where != "host":
                    raise ValueError("Missing CPU override")
                current.append([kind, int(size)])
                mapping.append(int(where == "device"))
        if weights and current != weights:
            raise ValueError("Tensor geometry changed")
        weights = current
        rows = []
        for kv, window in SETTINGS:
            setting, mode, tokens, *rest = next(lines).split()
            if (setting, mode, tokens) != (str(n), kv, str(window)):
                raise ValueError("Unexpected context order")
            row = list(map(int, rest))
            if len(row) != 7 or min(row) < 0 or max(row) > 2**42 or not min(row[:4]):
                raise ValueError("Missing or invalid memory field")
            rows.append(row)
        plans.append({"n": n, "on_device": mapping, "rows": rows})
    if next(lines, None) is not None:
        raise ValueError("Trailing records")
    return weights, plans


def measure(binary, lib, model, counts):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("LLAMA_", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"))}
    proc = subprocess.run(
        [binary, lib, model, *map(str, counts)], stdin=subprocess.DEVNULL, env=env,
        timeout=360, capture_output=True, preexec_fn=m.limits,
    )
    if proc.returncode:
        raise ValueError(f"{m.reason(proc.stderr)} (exit {proc.returncode})")
    return parse(proc.stdout, counts)


def check(plans, weights):
    """Every reduction in device model bytes must match the tensors that switched sides."""
    if [p["n"] for p in plans] != list(COUNTS) or len(weights) != 120:
        raise ValueError("Incomplete set of layer placements")
    base = plans[0]
    for p in plans:
        n = p["n"]
        if p["on_device"] != [0] * (3 * n) + base["on_device"][3 * n:]:
            raise ValueError("A tensor outside the requested range changed device")
        moved = sum(v[1] for v, bit in zip(weights[:3 * n], base["on_device"]) if bit)
        for row, start in zip(p["rows"], base["rows"]):
            if start[0] - row[0] != moved or row[3] - start[3] != moved:
                raise ValueError("Buffer delta differs from tensor placement")
            if row[6] != start[6] or row[1] != start[1] or row[4] != start[4]:
                raise ValueError("Check lazy, device and host cache bytes")


def run(binary, lib, model, item, cached=None):
    weights, plans = cached or ([], [])
    missing = [n for n in COUNTS if n not in {p["n"] for p in plans}]
    for start in range(0, len(missing), 10):
        current, rows = measure(binary, lib, model, missing[start:start + 10])
        if weights and current != weights:
            raise ValueError("Inconsistent model tensors across runs")
        weights = current
        plans.extend(rows)
    plans.sort(key=lambda p: p["n"])
    check(plans, weights)
    return {"build": m.key(item), "revision": item["revision"],
            "files": [f["sha256"] for f in item["parts"]],
            "weights": weights, "plans": plans}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--planner", required=True, type=Path)
    parser.add_argument("--lib", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--build", help="One owner/repo:LABEL (default all Qwen4 35B builds)")
    args = parser.parse_args()
    builds = selected()
    if args.build:
        if args.build not in builds:
            parser.error("Choose a Qwen4 35B build in data/moe-builds.csv")
        builds = {args.build: builds[args.build]}
    items, templates = m.templates(builds)
    args.out.mkdir(parents=True, exist_ok=True)
    for key in builds:
        path = args.out / filename(key)
        if path.exists():
            continue
        if shutil.disk_usage(args.out).free < 256 * m.MIB:
            raise OSError("Allow space for the temporary headers and reports")
        with tempfile.TemporaryDirectory(dir=args.out) as tmp:
            model = m.device.prepare(Path(tmp), items[key], templates)
            report = run(args.planner.resolve(), args.lib.resolve(), model, items[key])
        with path.open("x", encoding="utf-8") as file:
            json.dump(report, file, sort_keys=True, separators=(",", ":"))
        print(key, len(report["plans"]) * len(SETTINGS), flush=True)


if __name__ == "__main__":
    main()
