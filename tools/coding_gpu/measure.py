"""Collect every one-device layer placement using weight-free GGUF templates."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sizing

sys.path.insert(0, str(sizing.ROOT))
from which_gguf_device import parse_report

# Software Vulkan has a per-buffer limit. Keep KV in RAM for the two largest contexts.
CONTEXTS = tuple(2048 << i for i in range(8))
GPU_CONTEXTS = CONTEXTS[:6]
CACHES = ("f16", "q8_0", "q4_0")
SLOTS = [
    (no_kv_offload, kv, size)
    for no_kv_offload, sizes in [(False, GPU_CONTEXTS), (True, CONTEXTS)]
    for kv in CACHES
    for size in sizes
]
PACK = "0e358a9e65794baccdcbae5adafbc0c7128349d6d62f59dcca73d468557c53a2"
MIB = 2**20


def key(build):
    return build["repo"] + ":" + build["quant"]


def load(path):
    if (
        path.stat().st_size > 4 * MIB
        or hashlib.sha256(path.read_bytes()).hexdigest() != PACK
    ):
        raise ValueError("Check the coding template archive")
    with tarfile.open(path, "r:xz") as pack:
        index = json.load(pack.extractfile("manifest.json"))
        data = {
            member.name.split("/")[1]: pack.extractfile(member).read()
            for member in pack
            if member.name.startswith("templates/")
        }
    if any(hashlib.sha256(raw).hexdigest() != name for name, raw in data.items()):
        raise ValueError("Template digest mismatch")
    return index["builds"], data


def limits():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_AS, (14 << 30, 14 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (240, 260))


def run(command, folder):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("LLAMA_", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"))
    }
    env.update(HOME=str(folder), HF_HUB_OFFLINE="1")
    return subprocess.run(
        command,
        cwd=folder,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        env=env,
        preexec_fn=limits,
        timeout=600,
        check=True,
    )


def measure(program, lib, paths, build, placements, no_kv_offload):
    sizes = CONTEXTS if no_kv_offload else GPU_CONTEXTS
    cmd = [
        program,
        lib,
        paths[0],
        paths[1] if len(paths) == 2 else "-",
        str(sizes[0]),
        str(sizes[-1]),
        "any",
        *(["--no-kv-offload"] if no_kv_offload else []),
        *placements,
    ]
    text = run(cmd, paths[0].parent).stdout.decode("ascii")
    lines = iter(text.splitlines())
    meta, rows = None, {}
    for place in placements:
        name, label, *fields = next(lines).split()
        layers, extra, limit, experts, lazy = map(int, fields)
        if (name, label, layers, limit) != (
            "model",
            place,
            build["layers"],
            build["limit"],
        ):
            raise ValueError("Wrong model or placement")
        record = {
            "layers": layers,
            "extra": extra,
            "limit": limit,
            "experts": experts,
            "lazy": lazy,
        }
        if meta is not None and record != meta:
            raise ValueError("Metadata changed across placements")
        meta = record
        group = []
        for ram, cache, size in SLOTS:
            if ram != no_kv_offload:
                continue
            kind, kv, ctx, *values = next(lines).split()
            if (kind, kv, int(ctx)) != ("plan", cache, size):
                raise ValueError(
                    f"Missing plan for {key(build)}, {place}, {cache}, {size}"
                )
            fields = list(map(int, values))
            if (
                len(fields) != 6
                or min(fields) < 0
                or max(fields) > 2**44
                or not all(fields[i] for i in (2, 3))
                or (fields[0] == 0) != (place == "0")
                or (ram and fields[1])
            ):
                raise ValueError("Check the buffer sizes")
            group.append(fields)
        if len({(row[0], row[3]) for row in group}) != 1:
            raise ValueError("Expected fixed weight allocations")
        rows[place] = group
    if next(lines, None) is not None or len(rows) != len(placements):
        raise ValueError("Unexpected rows")
    return meta, rows


def fit(lib, paths, place, cache, ctx, no_kv_offload):
    cmd = [
        lib / "llama-fit-params",
        "--offline",
        "--fit-print",
        "on",
        "--log-jsonl",
        "-m",
        paths[0],
        "-ngl",
        "all" if place == "experts" else place,
        "--no-repack",
        "-c",
        str(ctx),
        "-fa",
        "on",
        "-ctk",
        cache,
        "-ctv",
        cache,
        "-b",
        "512",
        "-ub",
        "128",
        "-t",
        "2",
        "-tb",
        "2",
        "-dev",
        "Vulkan0",
    ]
    if no_kv_offload:
        cmd.append("--no-kv-offload")
    if len(paths) == 2:
        cmd.extend(["--ple", paths[1]])
    if place == "experts":
        cmd.append("--cpu-moe")
    # Some b13638 runs exit before the asynchronous JSON log reaches stdout.
    for attempt in range(3):
        stdout = run(cmd, paths[0].parent).stdout
        if b"fit_memory_breakdown" in stdout or b"Host " not in stdout:
            break
    rows = parse_report(stdout)
    if [(r["kind"], r["name"]) for r in rows] != [
        ("device", "Vulkan0"),
        ("host", "Host"),
    ]:
        raise ValueError("Expected the software Vulkan device and the host")
    return [r[k] for r in rows for k in ("model", "context", "compute", "self")]


def cases(index, meta):
    last = "experts" if meta["experts"] > 1 else str(meta["layers"] + meta["extra"])
    middle = str(meta["layers"] // 2)
    return [
        (False, "1", "f16", 2048),
        (False, middle, "f16", 32768),
        (False, "all", "q8_0", 65536),
        (False, last, "q4_0", 8192),
        (False, "0", CACHES[index % 3], 65536),
        (True, "0", "q4_0", 262144),
        (True, middle, "q8_0", 131072),
        (True, "all", "f16", 262144),
        (True, last if meta["experts"] > 1 else "all", "q4_0", 65536),
    ]


def compare(lib, paths, no_kv_offload, place, cache, ctx, group):
    values = group[SLOTS.index((no_kv_offload, cache, ctx))]
    expected = []
    for side in (values[:3], values[3:]):
        expected.extend([n // MIB for n in [*side, sum(side)]])
    cli = fit(lib, paths, place, cache, ctx, no_kv_offload)
    if expected != cli:
        raise ValueError(
            f"CLI mismatch at {place}, {cache}, {ctx}, RAM cache {no_kv_offload}"
        )
    return [no_kv_offload, place, cache, ctx, *cli]


def collect(program, lib, build, data, folder, index):
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        paths = sizing.files(Path(temp), build, data)
        meta, rows = measure(program, lib, paths, build, ["all"], False)
        # Prediction blocks count towards -ngl. Zero layers still uses the GPU backend.
        targets = [str(n) for n in range(meta["layers"] + meta["extra"] + 1)]
        if meta["experts"] > 1:
            targets.append("experts")
        for no_kv_offload in (False, True):
            pending = [*targets, "all"] if no_kv_offload else targets
            for i in range(0, len(pending), 8):
                details, more = measure(
                    program, lib, paths, build, pending[i : i + 8], no_kv_offload
                )
                if details != meta:
                    raise ValueError("Inconsistent layout")
                for place, values in more.items():
                    rows.setdefault(place, []).extend(values)
        checks = [
            compare(lib, paths, ram, place, cache, ctx, rows[place])
            for ram, place, cache, ctx in cases(index, meta)
        ]
    return {"key": key(build), "meta": meta, "rows": rows, "checks": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--templates", type=Path, required=True)
    parser.add_argument("--planner", type=Path, required=True)
    parser.add_argument("--lib", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", help="Limit to one owner/repo:quant")
    args = parser.parse_args()
    models, data = load(args.templates)
    args.out.mkdir(parents=True, exist_ok=True)
    todo = [
        (i, m) for i, m in enumerate(models) if not args.only or key(m) == args.only
    ]
    if not todo:
        parser.error("No such build in this snapshot")
    for i, model in todo:
        dest = args.out / f"{i:02d}.json"
        if dest.exists():
            parser.error(f"{dest.name} already exists. Use a fresh directory.")
        result = collect(
            args.planner.resolve(), args.lib.resolve(), model, data, args.out, i
        )
        with dest.open("x") as f:
            json.dump(result, f, separators=(",", ":"), sort_keys=True)
            f.write("\n")
        print(result["key"], len(result["rows"]) * len(SLOTS), "plans", flush=True)


if __name__ == "__main__":
    main()
