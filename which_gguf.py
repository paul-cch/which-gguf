#!/usr/bin/env python3
"""Find GGUF files within a memory budget. Only the public index is downloaded."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import urlopen

DATA_VERSION = "v1.0.0"
INDEX_SHA = "305815088bd9d4238961e9e04bcb4b797db9a8fbd60a016f5d90638f853e7be8"
HUB = "https://huggingface.co/datasets/paulccg/which-gguf/resolve"
APP = "https://paulccg-which-gguf.static.hf.space/"
GIB = 1 << 30
MAX_INDEX = 8 * 1024**2
ORDER = "Q4_K_M UD-Q4_K_M UD-Q4_K_XL Q4_K INT4-Q4_K Q4_0 QAD-Q4_0 MXFP4 MXFP4_MOE NVFP4 IQ4_XS IQ4_NL Q5_K_M UD-Q5_K_XL UD-Q5_K_M Q6_K UD-Q6_K UD-Q6_K_XL Q8_0 UD-Q8_K_XL Q3_K_M UD-Q3_K_XL Q2_K UD-Q2_K_XL".split()


def verified(blob):
    if hashlib.sha256(blob).hexdigest() != INDEX_SHA:
        raise ValueError(
            "The index does not match this release. Get a fresh copy from the project."
        )
    data = json.loads(blob)
    if data["schema"] != 1:
        raise ValueError("Unsupported index format")
    return data


def load_index(offline=False):
    local = Path(__file__).resolve().parent / "docs/catalog.json"
    cache = (
        Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "which-gguf"
    )
    path = cache / f"{INDEX_SHA}.json"
    for item in (local, path):
        if item.is_file():
            return verified(item.read_bytes())
    if offline:
        raise ValueError("No cached index. Run once online or use the full repository.")
    with urlopen(f"{HUB}/{DATA_VERSION}/catalog.json", timeout=25) as response:
        blob = response.read(MAX_INDEX)
    data = verified(blob)
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as temp:
        temp.write(blob)
    Path(temp.name).replace(path)
    return data


def context(value):
    raw = value.lower()
    n = int(raw[:-1]) * 1024 if raw.endswith("k") else int(raw)
    if n not in [2048 << i for i in range(8)]:
        raise argparse.ArgumentTypeError(
            "choose 2K, 4K, 8K, 16K, 32K, 64K, 128K or 256K"
        )
    return n


def normalized(value):
    return re.sub(r"[-_ /.:]", "", value.lower())


def candidates(index, args):
    terms = [normalized(t) for t in args.model.split()]
    for source in index["sources"]:
        text = normalized(
            source["name"] + " " + source["repo"] + " " + source["base_model"]
        )
        if args.check and args.model.casefold() != source["repo"].casefold():
            continue
        if not args.check and not all(token in text for token in terms):
            continue
        for b in source["variants"]:
            q = b["quant"]
            if args.quant and args.quant.upper() != q:
                continue
            bits = int(re.search(r"(?:[IT]?Q|FP|BF|F)(\d+)", q)[1])
            if not args.quant and bits < args.min_bits:
                continue
            profile = index["profiles"][b["profile"]]
            pair = profile[args.kv].get(str(args.context))
            if not pair:
                continue
            total = b["model_bytes"] + sum(pair)
            budget = round((args.memory - args.reserve) * GIB)
            spare = budget - total
            if spare < 0 and not args.check:
                continue
            file = b["files"][0]["path"]
            repo, rev = source["repo"], source["revision"]
            paths = [part["path"] for part in b["files"]]
            if not all(
                re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", p)
                for name in [repo, *paths]
                for p in name.split("/")
            ) or not re.fullmatch("[0-9a-f]{40}", rev):
                raise ValueError("Invalid source path")
            if args.pinned:
                folder = f"gguf-{rev[:8]}"
                run = (
                    f"hf download {repo} {' '.join(paths)} --revision {rev} --local-dir {folder}"
                    f" && llama-cli -m {folder}/{file}"
                )
            else:
                run = f"llama-cli -hf {repo} -hff {file} --no-mmproj"
            run += (
                f" -c {args.context} -fa on -ctk {args.kv} -ctv {args.kv} -b 512 -ub 128"
                f" -ngl {'0' if args.device == 'cpu' else 'auto'}"
            )
            setup = dict(
                repo=repo,
                quant=q,
                ctx=args.context,
                memory=args.memory,
                reserve=args.reserve,
                kv=args.kv,
                device=args.device,
            )
            row = {
                **setup,
                "model": source["name"],
                "status": "over"
                if spare < 0
                else "tight"
                if spare < GIB // 2
                else "fits",
                "available_bytes": budget,
                "file_bytes": sum(f["bytes"] for f in b["files"]),
                "model_bytes": b["model_bytes"],
                "context_bytes": pair[0],
                "compute_bytes": pair[1],
                "total_bytes": total,
                "spare_bytes": spare,
                "context_limit": b["context_limit"],
                "longest_fit_tokens": max(
                    (
                        int(n)
                        for n, buffers in profile[args.kv].items()
                        if b["model_bytes"] + sum(buffers) <= budget
                    ),
                    default=None,
                ),
                "total_bytes_by_cache": {
                    cache: b["model_bytes"] + sum(windows[str(args.context)])
                    for cache, windows in profile.items()
                    if str(args.context) in windows
                },
                "snapshot": index["snapshot"],
                "llama_cpp": index["llama_cpp"],
                "revision": rev,
                "files": b["files"],
                "command": run if spare >= 0 else None,
                "url": APP + "#" + urlencode(setup, safe="/"),
            }
            rank = ORDER.index(q) if q in ORDER else 100
            yield row, (0, rank, total) if bits >= 4 else (1, 0, -total)


def choose(index, args):
    # Source order is snapshot popularity, not a judgment of model quality.
    choices = {}
    for row, rank in candidates(index, args):
        key = (row["repo"], row["quant"]) if args.all else row["model"]
        if key not in choices or rank < choices[key][0]:
            choices[key] = (rank, row)
    rows = [r for _, r in choices.values()]
    if args.all:
        rows.sort(key=lambda r: r["total_bytes"])
    return rows[: args.limit]


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "model", nargs="?", default="", help="name or publisher, e.g. Qwen3.5-9B"
    )
    cli.add_argument(
        "-m", "--memory", type=float, required=True, help="total GiB in one memory pool"
    )
    cli.add_argument(
        "--device",
        choices=["cpu", "gpu", "mac"],
        default="cpu",
        help="GPU and Mac are rough estimates",
    )
    cli.add_argument(
        "--reserve",
        type=float,
        help="GiB kept free for other apps and runtime overhead",
    )
    cli.add_argument(
        "-c",
        "--context",
        type=context,
        default=32768,
        help="context tokens or 2K to 256K (default 32K)",
    )
    cli.add_argument("--kv", choices=["f16", "q8_0", "q4_0"], default="f16")
    cli.add_argument("--quant", help="exact quantization, overrides --min-bits")
    cli.add_argument(
        "--check",
        action="store_true",
        help="check an exact owner/repo and --quant, including over-budget plans",
    )
    cli.add_argument(
        "--min-bits",
        type=int,
        default=4,
        choices=range(1, 17),
        metavar="N",
        help="minimum nominal bits (default 4)",
    )
    cli.add_argument(
        "--limit", type=int, default=10, help="maximum results (default 10)"
    )
    cli.add_argument(
        "--all",
        action="store_true",
        help="show more than one file per model, smallest first",
    )
    cli.add_argument(
        "--pinned",
        action="store_true",
        help="print a download command pinned to the original revision",
    )
    cli.add_argument(
        "--json",
        action="store_true",
        help="emit records including paths, commands, and links",
    )
    cli.add_argument(
        "--offline", action="store_true", help="only use bundled or cached data"
    )
    args = cli.parse_args(argv)
    if args.check and (not args.quant or args.model.count("/") != 1):
        cli.error("--check needs a publisher/repository and --quant LABEL.")
    if args.reserve is None and 1 <= args.memory <= 2048:
        args.reserve = min(
            math.floor(args.memory * 2) / 4, {"cpu": 3, "mac": 4, "gpu": 1}[args.device]
        )
    if not (
        1 <= args.memory <= 2048 and 0 <= args.reserve < args.memory and args.limit > 0
    ):
        cli.error(
            "Use 1–2048 GiB, a smaller non-negative reserve and a positive result limit."
        )
    if any(
        not math.isfinite(n) or not (4 * n).is_integer()
        for n in (float(args.reserve), args.memory)
    ):
        cli.error("Use increments of 0.25 GiB.")
    try:
        index = load_index(args.offline)
        rows = choose(index, args)
    except (ValueError, OSError, URLError) as exc:
        cli.exit(1, f"Cannot load index. {exc}\n")
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0
    note = (
        "CPU plan"
        if args.device == "cpu"
        else "Approximation from CPU buffers, GPU allocations vary"
    )
    print(
        f"{note} · {args.memory - args.reserve:g} GiB available · {args.context} tokens · {args.kv} · {index['snapshot']}"
    )
    if not rows:
        if args.check:
            print("No indexed plan for that repository, label, context and cache.")
            print(APP + "inspect.html")
        else:
            print(
                "No matching plan fits. Try fewer tokens, another model, or a smaller quantization."
            )
        return 1
    print(f"{'GiB':>7} {'Spare':>7}  {'Quant':<14}  Repository")
    for r in rows:
        print(
            f"{r['total_bytes'] / GIB:7.2f} {r['spare_bytes'] / GIB:7.2f}  {r['quant']:<14}  {r['repo']}"
        )
    if args.check:
        row = rows[0]
        print(
            f"\n{row['status'].capitalize()} · {row['file_bytes'] / GIB:.2f} GiB on disk"
        )
        print(
            f"Weights {row['model_bytes'] / GIB:.2f} GiB · "
            f"context {row['context_bytes'] / GIB:.2f} GiB · "
            f"compute {row['compute_bytes'] / GIB:.2f} GiB"
        )
        print(
            " · ".join(
                f"{cache} {n / GIB:.2f} GiB"
                for cache, n in row["total_bytes_by_cache"].items()
            )
        )
        longest = row["longest_fit_tokens"]
        print(
            f"Longest sampled fit with {args.kv} is {longest // 1024}K."
            if longest
            else f"No sampled context fits with {args.kv}."
        )
        if row["command"]:
            print(row["command"])
        print(row["url"])
    else:
        print(f"\nFirst match\n{rows[0]['command']}\n{rows[0]['url']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
