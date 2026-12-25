"""Plan the Neutrino-2 Q5_0 GGUF on your device before downloading weights.

This archive contains a sizing template. It uses your local llama-fit-params.
No network access or inference is required. Powered by Neutrino, Fermion Research.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import lzma
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import which_gguf_device as planner

PREFIX = "9a3168b6b489bad7da1cc1d7a53a26e9246faf5db26a24f63a4a56b01b3d8dfa"
HEADER = "806171aabf08166a2ae5381b6682a63d1fc94da0aafdb22113eab878f8b0eec6"
PAYLOAD = 18_648_080_320 - 11_999_872
CREDIT = "Powered by Neutrino, Fermion Research"
DEFAULT = ["0", "24", "25", "26", "28", "32", "36", "40", "44", "48", "all"]


def read_template():
    with zipfile.ZipFile(Path(__file__).parent) as archive:
        raw = archive.read("shape.xz")
    data = lzma.decompress(raw, memlimit=32 * 2**20)
    if len(data) != 2_949_792 or hashlib.sha256(data).hexdigest() != PREFIX:
        raise ValueError("Check the sizing template SHA-256.")
    return data


def run(args):
    with tempfile.TemporaryDirectory(prefix="neutrino-fit-") as tmp:
        args.file = Path(tmp) / "sizing.gguf"
        planner.sparse(args.file, read_template(), PAYLOAD)
        result = planner.run(args)
    result.update(
        source="template",
        template_sha256=PREFIX,
        header_sha256=HEADER,
        model="Neutrino-2 Q5_0",
        credit=CREDIT,
    )
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument(
        "-c",
        "--context",
        type=planner.context,
        default=8192,
        help="Up to 128K tokens, including reply (default 8K)",
    )
    cli.add_argument(
        "--kv", choices=["f16", "q8_0", "q8_0/q4_0", "q4_0"], default="f16"
    )
    cli.add_argument(
        "--binary", default=planner.BINARY, help="Path to llama-fit-params"
    )
    cli.add_argument(
        "--device",
        help="Device from llama-fit-params --list-devices, e.g. CUDA0 or MTL0",
    )
    cli.add_argument("--no-kv-offload", action="store_true", help="Keep KV on the CPU")
    group = cli.add_mutually_exclusive_group()
    group.add_argument(
        "--gpu-layers",
        type=planner.layers,
        help="Comma-separated -ngl counts. Default " + ",".join(DEFAULT),
    )
    group.add_argument(
        "--n-cpu-moe",
        type=planner.expert_counts,
        help="Keep the first N blocks of experts on CPU. For example, 0,8,16,24 or 0..24",
    )
    group.add_argument(
        "--moe-cache-mib",
        type=planner.cache_sizes,
        help="Keep all experts on CPU and compare cache sizes, e.g. 0,2048,4096",
    )
    cli.add_argument(
        "--json",
        action="store_true",
        help="Export a report for the Which GGUF? memory viewer",
    )
    a = cli.parse_args()
    if a.device and not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", a.device):
        cli.error("Use a single device name or omit --device.")
    if a.context > 131072:
        cli.error("The GGUF declares up to 131,072 tokens.")
    if a.n_cpu_moe and max(a.n_cpu_moe) > 24:
        cli.error("There are 24 distinct expert blocks.")
    if a.moe_cache_mib and max(a.moe_cache_mib) > 16038:
        cli.error("The routed weights total 16,038 MiB.")
    if not shutil.which(a.binary):
        cli.error(planner.USAGE)
    a.cpu_moe = False
    if a.gpu_layers is None:
        a.gpu_layers = ["all"] if a.n_cpu_moe or a.moe_cache_mib else DEFAULT
    print(CREDIT, file=sys.stderr)
    print(
        "Planning Q5_0 allocations with your llama.cpp build. No model download.",
        file=sys.stderr,
    )
    try:
        result = run(a)
    except (
        ValueError,
        KeyError,
        OSError,
        subprocess.SubprocessError,
        zipfile.BadZipFile,
        lzma.LZMAError,
    ) as e:
        cli.exit(
            1,
            (
                str(e)
                if isinstance(e, ValueError)
                else "Check your archive, temporary drive and llama-fit-params."
            )
            + "\n",
        )
    if a.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        planner.render(result)
        print(
            "For unified memory, budget for all rows together. Use --json to compare in the memory viewer."
        )


if __name__ == "__main__":
    main()
