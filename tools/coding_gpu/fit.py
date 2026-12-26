"""Plan a coding leaderboard build on one local GPU. No downloads or inference."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUNDLED = HERE.is_file() and zipfile.is_zipfile(HERE)
if not BUNDLED:
    sys.path.insert(0, str(HERE.parents[1]))
import which_gguf_device as device

PACK = "coding-templates.tar.xz"
SHA256 = "0e358a9e65794baccdcbae5adafbc0c7128349d6d62f59dcca73d468557c53a2"
SNAPSHOT = "497784eade9e6d78981d7e984f1685b213d29513"
CONTEXTS = tuple(2048 << i for i in range(8))
CACHES = ("f16", "q8_0", "q4_0")
# (extra prediction blocks counted by -ngl, experts per layer).
# Verified against llama_model_n_layer_nextn and llama_model_n_expert for this fixed set.
LAYOUTS = {
    ("deepseek41", 40): (0, 384),
    ("flint", 49): (0, 256),
    ("inkling2_loop", 48): (0, 128),
    ("lfm3", 24): (0, 0),
    ("muse-glimmer", 52): (0, 0),
    ("nanbeige", 44): (0, 0),
    ("nemochonk", 40): (0, 512),
    ("qwen35", 64): (1, 0),
    ("qwen4exp", 40): (1, 256),
    ("qwen4exp", 48): (0, 512),
}


def catalog():
    if BUNDLED:
        with zipfile.ZipFile(HERE) as source:
            raw = source.read(PACK)
    else:
        raw = (HERE.parents[1] / "data" / PACK).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError(f"{PACK} changed. Get a fresh copy from the release.")
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:xz") as pack:
        manifest = json.load(pack.extractfile("manifest.json"))
        builds = {b["repo"] + ":" + b["quant"]: b for b in manifest["builds"]}
        if len(builds) != 74 or manifest["snapshot"] != "2026-12-26":
            raise ValueError("Check the coding snapshot")
    return builds, raw


def placements(build):
    layers = build["layers"]
    extra, experts = LAYOUTS[build["architecture"], layers]
    return (
        [str(n) for n in range(layers + extra + 1)]
        + ["all"]
        + (["experts"] if experts else [])
    )


def choose(build, requested):
    allowed = placements(build)
    if requested == "scan":
        return allowed
    selected = list(dict.fromkeys(requested.lower().split(",")))
    if not all(name in allowed for name in selected):
        raise ValueError("Use scan or a comma-separated subset of " + ",".join(allowed))
    return selected


def materialize(directory, build, raw):
    parts = build["parts"]
    count = len(parts) - int("ple" in build)
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:xz") as pack:
        data = {}
        for part in parts:
            sha = part["template"]
            header = pack.extractfile("templates/" + sha).read()
            if (
                len(header) != part["header_bytes"]
                or hashlib.sha256(header).hexdigest() != sha
            ):
                raise ValueError("Invalid sizing template")
            data[sha] = header
    # A --ple table follows the complete set of numbered shards.
    first = device.prepare(directory, {"parts": parts[:count]}, data)
    if count == len(parts):
        return [first]
    extra = parts[-1]
    table = directory / "table.gguf"
    device.sparse(table, data[extra["template"]], extra["payload_bytes"])
    return [first, table]


def arguments(paths, target, place, ctx, kv, no_kv_offload=False):
    ngl = "all" if place == "experts" else place
    options = [
        "--offline",
        "--fit-print",
        "on",
        "--log-jsonl",
        "-m",
        str(paths[0]),
        "-ngl",
        ngl,
        "--no-repack",
        "-c",
        str(ctx),
        "-fa",
        "on",
        "-ctk",
        kv,
        "-ctv",
        kv,
        "-b",
        "512",
        "-ub",
        "128",
        "-t",
        "2",
        "-tb",
        "2",
        "-dev",
        target,
    ]
    if len(paths) == 2:
        options.extend(["--ple", str(paths[1])])
    if place == "experts":
        options.append("--cpu-moe")
    if no_kv_offload:
        options.append("--no-kv-offload")
    return options


def measure(binary, paths, target, place, ctx, kv, no_kv_offload=False):
    cmd = [binary, *arguments(paths, target, place, ctx, kv, no_kv_offload)]
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("LLAMA_ARG_", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"))
    }
    env["HF_HUB_OFFLINE"] = "1"
    # b13638 occasionally exits after printing the host line but before its
    # asynchronous JSON log flushes. Never estimate from a partial report.
    for _ in range(3):
        run = subprocess.run(
            cmd,
            check=False,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=120,
        )
        if run.returncode:
            raise ValueError(
                f"Planner failed at {place} (exit {run.returncode}). Check the device, cache and llama.cpp version."
            )
        if b"fit_memory_breakdown" in run.stdout or not re.search(
            rb"(?m)^Host \d+ ", run.stdout
        ):
            break
    rows = device.parse_report(run.stdout)
    if sorted(r["kind"] for r in rows) != ["device", "host"]:
        raise ValueError(
            "Expected one GPU and one host with repacking off. Check the selected backend."
        )
    gpu, host = sorted(rows, key=lambda r: r["kind"])
    if (
        gpu["name"].casefold() != target.casefold()
        or not gpu["self"]
        or not host["self"]
    ):
        raise ValueError(
            "The chosen device or its allocation is missing. Run llama-fit-params --list-devices."
        )
    # The CLI truncates each component to MiB. A positive layer request can
    # report zero model MiB, e.g. 12,416 bytes at -ngl 1 on NemoChonk.
    if place == "0" and gpu["model"] != 0:
        raise ValueError(f"Unexpected GPU weight allocation for -ngl {place}.")
    if no_kv_offload and gpu["context"]:
        raise ValueError("The planner still placed context memory on the device.")
    return {"placement": place, "gpu": gpu, "host": host}


def probe(args):
    builds, raw = catalog()
    if args.list:
        for key in builds:
            print(key)
        return
    if args.model not in builds:
        raise ValueError("Choose owner/repo:quant from --list.")
    if (
        not args.device
        or device.buffer_label("device", args.device, 0) != args.device
        or " " in args.device
    ):
        raise ValueError(
            "Specify one --device, for example CUDA0. Run llama-fit-params --list-devices for names."
        )
    if args.context not in CONTEXTS:
        raise ValueError("Choose 2k, 4k, 8k, 16k, 32k, 64k, 128k or 256k.")
    build = builds[args.model]
    if args.context > build["limit"]:
        raise ValueError("The context exceeds this model’s declared limit.")
    selected = choose(build, args.layers)
    binary = shutil.which(args.fit_params)
    if not binary:
        raise ValueError(device.USAGE)
    with tempfile.TemporaryDirectory(prefix="coding-fit-") as folder:
        paths = materialize(Path(folder), build, raw)
        tests = []
        for n, place in enumerate(selected, 1):
            if sys.stderr.isatty():
                print(f"{n}/{len(selected)}  {place}", file=sys.stderr, flush=True)
            tests.append(
                measure(
                    binary,
                    paths,
                    args.device,
                    place,
                    args.context,
                    args.kv,
                    args.no_kv_offload,
                )
            )
    if args.json:
        print(
            json.dumps(
                {
                    "schema": "coding-fit/2",
                    "no_kv_offload": args.no_kv_offload,
                    "snapshot": SNAPSHOT,
                    "templates": SHA256,
                    "model": args.model,
                    "revision": build["revision"],
                    "device": tests[0]["gpu"]["name"],
                    "context": args.context,
                    "kv": args.kv,
                    "unit": "MiB",
                    "results": tests,
                },
                indent=2,
            )
        )
    else:
        print(f"{args.model}   {args.device}   {args.context} tokens   {args.kv}")
        if args.no_kv_offload:
            print(
                "KV cache in system RAM (--no-kv-offload). GPU compute buffers may remain."
            )
        print("Placement      GPU MiB      RAM MiB    GPU weights    RAM weights")
        for r in tests:
            print(
                f"{r['placement']:>9}{r['gpu']['self']:13}{r['host']['self']:13}"
                f"{r['gpu']['model']:15}{r['host']['model']:15}"
            )
        print("Whole MiB rounded down. 0 MiB can mean less than 1 MiB. Leave headroom.")
        if "0" in selected:
            print(
                "0 puts no weight layers on the GPU. Use a CPU plan for CPU-only runs."
            )
        if "all" in selected:
            print(
                "all requests maximum offload. Check the RAM weights column for what stays on the host."
            )
        if "experts" in selected:
            print(
                "experts requests -ngl all --cpu-moe. GPU weight placement can vary by backend."
            )


def main(argv=None):
    cli = argparse.ArgumentParser(
        description=__doc__,
        epilog="For CPU cache precision use coding-fit.pyz --check-cache --help.",
    )
    cli.add_argument("model", nargs="?", help="Exact owner/repo:quant from --list")
    cli.add_argument("--list", action="store_true", help="List all builds and exit")
    cli.add_argument("--device", help="One backend device name, e.g. CUDA0 or Vulkan0")
    cli.add_argument(
        "-c",
        "--context",
        type=device.context,
        default=32768,
        help="2k through 256k in powers of two (default 32k)",
    )
    cli.add_argument("--kv", choices=CACHES, default="f16")
    cli.add_argument(
        "--no-kv-offload",
        "-nkvo",
        action="store_true",
        help="Keep KV buffers and KQV work on the CPU for every placement",
    )
    cli.add_argument(
        "--layers",
        default="scan",
        help="scan (all placements) or e.g. 0,10,20,all,experts. Use experts only on MoE.",
    )
    cli.add_argument(
        "--fit-params",
        default="llama-fit-params",
        help="Path to your local llama-fit-params",
    )
    cli.add_argument(
        "--json", action="store_true", help="Produce a report for the offline viewer"
    )
    try:
        probe(cli.parse_args(argv))
    except (
        ValueError,
        KeyError,
        OSError,
        subprocess.SubprocessError,
        tarfile.TarError,
        zipfile.BadZipFile,
    ) as exc:
        cli.exit(2, f"coding-fit: {exc}\n")


if __name__ == "__main__":
    main()
