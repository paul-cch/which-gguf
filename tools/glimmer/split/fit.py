"""Compare layer and feed-forward offload on your GPU without downloading the 8.05 GB Glimmer GGUF."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUNDLED = HERE.suffix == ".pyz" and HERE.is_file()
if not BUNDLED:
    sys.path.insert(0, str(HERE.parents[2]))
import which_gguf_device as device

REPO = "verycoololiver/Muse-Glimmer-1.5-30B-8GB-GGUF"
REV = "69a72d12102017b864d27112770d209a0bff0f0a"
NAME = "muse-glimmer-1.5-30b-true8gb-gptq.gguf"
SHA = "99db661508e49ec7678f360c60a3182c314bd2d796bfbb61c6d107652e0be70f"
LAYOUT = "a3b4089c8992ad76e555a703a6892beb453fd70537f644a4644e13034f803d9a"
PAYLOAD = 8035595776
CACHES = ("q4_0", "q8_0", "f16")
CONTEXTS = (8192, 16384, 32768, 65536)
DEVICE = r"(?:CUDA|Vulkan|ROCm|HIP|SYCL|OpenCL|CANN|MUSA)[0-9]{0,3}"
VERSION = "glimmer-split-1"
# Adapt the three rules from the pinned model card. Keep a single -ot.
EMBED = r"^token_embd\.weight=CPU"
RULES = {
    "card:8": EMBED,
    "card:6": EMBED + r",blk\.(2[0-9])\.ffn_.*=CPU",
    "card:4": EMBED + r",blk\.(1[2-9]|2[0-9]|3[0-5])\.ffn_.*=CPU",
}
PLACES = (
    *(f"layers:{i}" for i in [*range(53), "all"]),
    *(f"ffn:{i}" for i in range(53)),
    *RULES,
)
FIELDS = ("model", "context", "compute", "self")


def layout():
    if BUNDLED:
        with zipfile.ZipFile(HERE) as source:
            raw = source.read("layout.bin")
    else:
        raw = (HERE.parents[2] / "data/glimmer-8gb/layout.bin").read_bytes()
    if hashlib.sha256(raw).hexdigest() != LAYOUT:
        raise ValueError("Unexpected sizing layout. Get a fresh copy from the release.")
    return raw


def select(text):
    if text == "scan":
        return PLACES
    choices = text.split(",")
    if len(choices) != len(set(choices)) or any(x not in PLACES for x in choices):
        raise ValueError(
            "Use scan or distinct placements e.g. layers:27,ffn:33,card:4."
        )
    return tuple(choices)


def flags(place, ctx, kv):
    if place not in PLACES or ctx not in CONTEXTS or kv not in CACHES:
        raise ValueError("Unknown placement, context or cache.")
    group, number = place.split(":")
    options = ["-ngl", number if group == "layers" else "all"]
    if group == "ffn":
        options += ["--n-cpu-ffn", number]
    elif group == "card":
        options += ["-ot", RULES[place]]
    return options + [
        "--fit",
        "off",
        "-c",
        str(ctx),
        "-b",
        "256",
        "-ub",
        "256",
        "-t",
        "2",
        "-tb",
        "2",
        "-fa",
        "on",
        "-ctk",
        kv,
        "-ctv",
        kv,
        "--no-repack",
    ]


def invoke(binary, args):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("LLAMA_ARG_", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"))
    }
    env["HF_HUB_OFFLINE"] = "1"
    return subprocess.run(
        [binary, *args],
        check=False,
        stdin=subprocess.DEVNULL,
        env=env,
        capture_output=True,
        timeout=120,
    )


def version(binary):
    run = invoke(binary, ["--version"])
    match = re.search(
        rb"\bbuild (\d{1,8}), commit ([a-fA-F0-9]{7,40})\b", run.stdout + run.stderr
    )
    if run.returncode or not match:
        raise ValueError(
            "Cannot identify llama-fit-params. Try the official llama.cpp b13710 build."
        )
    return "b" + match[1].decode() + "-" + match[2].decode().lower()


def measure(binary, path, target, place, ctx, kv):
    args = [
        "--offline",
        "--log-jsonl",
        "--fit-print",
        "on",
        "-m",
        str(path),
        "-dev",
        target,
        *flags(place, ctx, kv),
    ]
    # An async logger can exit after the plain table but before the JSON.
    # Do not reconstruct totals from truncated components.
    for _ in range(3):
        run = invoke(binary, args)
        if run.returncode:
            raise ValueError(
                f"{place} failed (exit {run.returncode}). Check --list-devices and support for this cache and placement. Tested with b13710."
            )
        if b"fit_memory_breakdown" in run.stdout or not re.search(
            rb"(?m)^Host \d+ ", run.stdout
        ):
            break
    rows = device.parse_report(run.stdout)
    if sorted(row["kind"] for row in rows) != ["device", "host"]:
        raise ValueError(
            "Expected one GPU and one host with repacking off. Check the selected backend."
        )
    gpu, host = sorted(rows, key=lambda x: x["kind"])
    if gpu["name"] != target or not gpu["self"] or not host["self"]:
        raise ValueError(
            "Expected allocations on the selected GPU and the host. Check the exact name from --list-devices."
        )
    if not gpu["context"] + host["context"] or not gpu["model"] + host["model"]:
        raise ValueError("Incomplete context or weight plan.")
    if place == "layers:0" and gpu["model"]:
        raise ValueError("Unexpected GPU weights at -ngl 0.")
    return [place, *(row[field] for row in (gpu, host) for field in FIELDS)]


def probe(args):
    if not re.fullmatch(DEVICE, args.device):
        raise ValueError("Use one device with separate memory, e.g. CUDA0 or Vulkan0.")
    places = select(args.only)
    binary = shutil.which(args.fit_params)
    if not binary:
        raise ValueError(
            "Install llama-fit-params from llama.cpp or use --fit-params PATH."
        )
    build = version(binary)
    with tempfile.TemporaryDirectory(prefix="glimmer-") as work:
        path = Path(work) / "sizing.gguf"
        device.sparse(path, layout(), PAYLOAD)
        rows = [
            measure(binary, path, args.device, p, args.context, args.kv) for p in places
        ]
    return {
        "schema": VERSION,
        "sha256": SHA,
        "build": build,
        "device": args.device,
        "context": args.context,
        "cache": args.kv,
        "rows": rows,
    }


def display(report):
    print(
        f"{report['build']}  {report['device']}  {report['context']} tokens  {report['cache']}  MiB"
    )
    print("Placement      GPU    Host     GPU weights    GPU KV   Host KV")
    for place, gw, gc, _, gpu, _, hc, _, host in report["rows"]:
        print(f"{place:12} {gpu:5} {host:7} {gw:15} {gc:9} {hc:9}")
    print("Truncated MiB. Leave headroom for the runtime, display and other apps.")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument(
        "--device",
        required=True,
        help="Exact name from llama-fit-params --list-devices, e.g. CUDA0",
    )
    cli.add_argument(
        "-c",
        "--context",
        type=device.context,
        default=8192,
        choices=CONTEXTS,
        help="8K, 16K, 32K or 64K (default 8K)",
    )
    cli.add_argument(
        "--kv",
        choices=CACHES,
        default="q4_0",
        help="Key and value types (default q4_0)",
    )
    cli.add_argument(
        "--only",
        default="scan",
        help="Default scan checks 110 placements. For a subset use e.g. layers:27,ffn:33,card:4",
    )
    cli.add_argument(
        "--fit-params",
        default="llama-fit-params",
        help="Path to your local llama-fit-params",
    )
    cli.add_argument(
        "--json", action="store_true", help="Print a report for the offline viewer"
    )
    try:
        args = cli.parse_args(argv)
        report = probe(args)
        if args.json:
            print(json.dumps(report, separators=(",", ":")))
        else:
            display(report)
    except (
        ValueError,
        KeyError,
        OSError,
        subprocess.SubprocessError,
        zipfile.BadZipFile,
    ) as exc:
        cli.exit(2, f"glimmer-fit: {exc}\n")


if __name__ == "__main__":
    main()
