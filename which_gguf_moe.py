#!/usr/bin/env python3
"""Compare llama.cpp expert cache requests with separate RAM and VRAM budgets."""

from __future__ import annotations

import argparse
import json
import math
import sys
from urllib.parse import urlencode

import which_gguf as plans

DIGEST = "c61043a9f399ac6e52f502acb2c10197fb9c05144b272f5096b5cda5924fbd09"
URL = "https://github.com/paul-cch/which-gguf/releases/download/v1.7.0/moe-plans.json.gz"
SITE = "https://paul-cch.github.io/which-gguf/moe/"
LIMITS = (
    "One software Vulkan device, llama.cpp b13638. The expert weights stay in system RAM. "
    "Fixed cache requests. Physical allocations, peak usage and speed can differ."
)
SIZES = (0, 1024, 2048, 3072, 4096, 5120, 6144, 8192, 12288, 16384, 24576)
TYPES = ("f16", "q8_0", "q4_0")
CONTEXTS = tuple(2048 << i for i in range(6))


def load(offline):
    return plans.load_verified(
        "moe/plans.json.gz", DIGEST, URL, offline, schema="which-gguf-moe/1"
    )


def budget(text):
    value = float(text)
    if not math.isfinite(value) or not 0 <= value <= 4096:
        raise argparse.ArgumentTypeError("Use available GiB from 0 to 4096")
    return value or 0.0


def request(text):
    if text == "auto":
        return text
    if text not in {str(n) for n in SIZES}:
        raise argparse.ArgumentTypeError(
            "Use auto or an expert cache request in MiB from " + ", ".join(map(str, SIZES))
        )
    return int(text)


def arguments(argv, prog):
    p = argparse.ArgumentParser(description=__doc__, prog=prog, allow_abbrev=False)
    p.add_argument("query", nargs="?", default="", help="Model name, owner/repo:LABEL or public GGUF URL")
    p.add_argument("--vram", required=True, type=budget, help="Available GiB on one discrete GPU after reserves")
    p.add_argument("--ram", required=True, type=budget, help="Available GiB of system RAM after reserves")
    p.add_argument("-c", "--context", type=plans.context, choices=CONTEXTS, default=32768, help="2K to 64K")
    p.add_argument("--kv", choices=TYPES, default="f16", help="Precision of keys and values")
    p.add_argument("--moe-cache-mib", "--cache", type=request, default="auto", dest="cache",
                   help="Expert cache request in MiB or auto for the largest fit without a warning")
    p.add_argument("--quant", help="Restrict the search to this exact file label")
    p.add_argument("--limit", type=int, default=10, help="Maximum results, 1 to 614")
    p.add_argument("--all", action="store_true", help="Include over-budget and missing plans in searches")
    p.add_argument("--json", action="store_true", help="Include all sampled requests for each result")
    p.add_argument("--offline", action="store_true", help="Only use the local index")
    args = p.parse_args(argv)
    if not 1 <= args.limit <= 614:
        p.error("Use --limit 1 through 614")
    return args


def matches(data, args):
    query = args.query.strip()
    link = plans.hub_link(query)
    label = args.quant or ""
    if not link and "/" in query:
        if ":" in query:
            repo, _, quant = query.partition(":")
            if not quant:
                raise ValueError("Add the quantization label after the colon")
            link = repo, "main", None, quant
        else:
            link = query, "main", None, None
    builds = [(s, b) for s in data["sources"] for b in s["builds"]]
    if link:
        repo, revision, path, quant = link
        if path or quant:
            repo, quant = plans.link_build(
                link, ((s["repo"], s["revision"], b["quant"], [f["path"] for f in b["files"]])
                       for s, b in builds)
            )
            if label and label.casefold() != quant.casefold():
                raise ValueError("The chosen GGUF and --quant disagree")
            label = quant
        builds = [(s, b) for s, b in builds
                  if s["repo"].casefold() == repo.casefold() and revision in ("main", s["revision"])]
        if not builds:
            raise ValueError("Repository or revision missing from the mixture-of-experts snapshot")
    else:
        words = [plans.normalized(w) for w in query.split()]
        builds = [(s, b) for s, b in builds if all(
            w in plans.normalized(s["name"] + s["repo"] + b["quant"] + b["files"][0]["path"])
            for w in words
        )]
    if label:
        builds = [(s, b) for s, b in builds if b["quant"].casefold() == label.casefold()]
        if link and not builds:
            raise ValueError("No matching weight label for that repository in this snapshot")
    return builds, bool(link and label)


def compare(grid, args):
    raw = [r for r in grid if r[0] == args.context]
    base = next((sum(r[2:5]) for r in raw if not r[1]), None)
    series = []
    best = None
    for r in raw:
        gpu, ram = sum(r[2:5]), sum(r[5:8])
        spare = math.floor(args.vram * plans.GIB) - gpu
        free = math.floor(args.ram * plans.GIB) - ram
        warning = None
        if r[10]:
            warning = "disabled"
        elif r[9]:
            warning = "partial"
        elif r[1] and base is None:
            warning = "unknown"
        elif r[1] and gpu <= base:
            warning = "unchanged"
        result = {
            "requested_mib": r[1], "device_bytes": gpu, "host_bytes": ram,
            "spare_vram_bytes": spare, "spare_ram_bytes": free,
            "device_change_bytes": gpu - base if base is not None else None,
            "within_budgets": min(spare, free) >= 0, "warning": warning,
        }
        series.append(result)
        if result["within_budgets"] and not warning:
            best = result
    cache = args.cache if args.cache != "auto" else best["requested_mib"] if best else 0
    selected = next((p for p in series if p["requested_mib"] == cache), None)
    return selected, best, series


def evaluate(data, source, build, args):
    group = data["groups"][build["group"]]
    selected, best, series = compare(group["kv"][args.kv]["rows"], args)
    link = SITE + "#" + urlencode({
        "repo": source["repo"], "quant": build["quant"], "ctx": args.context,
        "kv": args.kv, "vram": str(args.vram).removesuffix(".0"),
        "ram": str(args.ram).removesuffix(".0"), "cache": args.cache,
    }, safe="/")
    flags = None
    if selected and selected["within_budgets"] and not selected["warning"]:
        flags = (
            f"-ngl all --cpu-moe --no-repack --moe-cache-mib {selected['requested_mib']} "
            f"-c {args.context} -fa on -ctk {args.kv} -ctv {args.kv} -b 512 -ub 128 -t 2"
        )
    return {
        "repo": source["repo"], "model": source["name"], "quant": build["quant"],
        "revision": source["revision"], "files": build["files"], "download_bytes": build["bytes"],
        "selected": selected, "largest_clean_fit_mib": best["requested_mib"] if best else None,
        "requests": series, "flags": flags, "url": link,
    }


def search(data, args):
    matches_list, exact = matches(data, args)
    items = [evaluate(data, s, b, args) for s, b in matches_list]
    fits = [item for item in items if item["selected"] and item["selected"]["within_budgets"]]
    rows = items if exact or args.all else fits
    return {
        "available_vram_gib": args.vram, "available_ram_gib": args.ram,
        "context_tokens": args.context, "kv": args.kv, "cache_mib": args.cache,
        "llama_cpp": data["llama"], "limits": LIMITS,
        "matching_builds": len(items), "within_budgets": len(fits),
        "matching_models_within_budgets": len({r["model"] for r in fits}),
        "results": rows[:args.limit],
    }


def show(response):
    print(LIMITS)
    print(f"{response['within_budgets']} of {response['matching_builds']} builds within both budgets "
          f"across {response['matching_models_within_budgets']} models.")
    for item in response["results"]:
        print(f"\n{item['repo']}:{item['quant']}")
        r = item["selected"]
        if not r:
            print("  No measured plan. Try another context or cache size.")
        else:
            status = "within budgets" if r["within_budgets"] else "over budget"
            print(f"  {r['requested_mib']} MiB requested · {r['device_bytes']/plans.GIB:.2f} GiB VRAM · "
                  f"{r['host_bytes']/plans.GIB:.2f} GiB RAM · {status}")
            if r["warning"]:
                print("  Expert cache warning", r["warning"])
            if item["flags"]:
                print("  Check your hardware before using these settings.")
                print("  " + item["flags"])
        print("  " + item["url"])


def main(argv=None, *, prog="which-gguf-moe"):
    args = arguments(argv, prog)
    try:
        # Validate pasted links before any request for the public archive.
        plans.hub_link(args.query)
        result = search(load(args.offline), args)
    except (OSError, ValueError) as err:
        print(f"{prog}: {err}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        show(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
