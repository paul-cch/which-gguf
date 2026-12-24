"""Find the longest llama.cpp CPU context for one indexed GGUF without downloading weights."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
from urllib.parse import urlencode

import which_gguf as plans

REVISION = "6bf9cad5becd54efc9c5d132b15e2fa5a7b1138d"
DIGEST = "833c96c041be68470c09381bdb78ddb406d61f4f41e7da9cce0e2811794a7e37"
URL = f"{plans.HUB}/{REVISION}/context-length/plans.json"
SITE = "https://paul-cch.github.io/which-gguf/context-length/"
FIRST, LAST, STEP = 2048, 262144, 256
FORMATS = ("f16", "q8_0", "q4_0")
PAIRS = (
    *FORMATS[:2],
    "q8_0:q4_0",
    "q4_0:q8_0",
    "q4_0",
    "f16:q8_0",
    "f16:q4_0",
    "q8_0:f16",
    "q4_0:f16",
)
COLUMNS = ["context_bytes", "compute_bytes", "chat_compute_bytes"]
GIB = plans.GIB


def load(offline):
    return plans.load_verified(
        "context-length/plans.json", DIGEST, URL, offline, schema=2
    )


def decode(codes, n):
    if not (
        isinstance(codes, list)
        and len(codes) % 2 == 1
        and all(type(i) is int for i in codes)
        and 1 <= n <= (LAST - FIRST) // STEP + 1
    ):
        raise ValueError("Invalid planner series")
    points = [codes[0]]
    for count, delta in zip(codes[1::2], codes[2::2], strict=True):
        if not 0 < count <= n - len(points):
            raise ValueError("Invalid series length")
        start = points[-1]
        points.extend(start + i * delta for i in range(1, count + 1))
    if len(points) != n or min(points) < 1 or max(points) >= 2**53:
        raise ValueError("Invalid allocation")
    return points


def resolve(catalog, model):
    address = plans.hub_link(model)
    if address:
        if not address[2] and not address[3]:
            raise ValueError("Choose a specific GGUF URL or OWNER/REPO:QUANT.")
        repo, quant = plans.catalog_link(catalog, address)
        spec = repo + ":" + quant
    else:
        spec = model.strip()
    repo, sep, quant = spec.partition(":")
    if not sep or ":" in quant or not quant or repo.count("/") != 1:
        raise ValueError(
            "Supply a public GGUF file link or OWNER/REPO:QUANT, e.g. unsloth/Qwen4-35B-A3B-GGUF:UD-IQ3_XXS"
        )
    for s in catalog["sources"]:
        if s["repo"].casefold() != repo.casefold():
            continue
        for b in s["variants"]:
            if b["quant"].casefold() == quant.casefold():
                return s, b
        raise ValueError(
            "Choose a quantization from " + ", ".join(b["quant"] for b in s["variants"])
        )
    raise ValueError(
        "No matching repository in the pinned catalog. Check the file at "
        + plans.APP
        + "inspect.html"
    )


def allocations(catalog, data, build, mode):
    n = (min(build["context_limit"], LAST) - FIRST) // STEP + 1
    if not (
        mode in ("chat", "batch", "library")
        and data["schema"] == 2
        and isinstance(data.get("separate"), dict)
        and data["catalog_sha256"] == plans.INDEX_SHA
        and all(data[k] == catalog[k] for k in ("llama_cpp", "snapshot"))
        and data["columns"] == COLUMNS
        and (data["first"], data["last"], data["step"]) == (FIRST, LAST, STEP)
        and len(data["profiles"])
        == len(catalog["profiles"])
        == len(data["vocab_counts"])
        and all(type(v) is int and 0 < v <= 2000000 for v in data["vocab_counts"])
    ):
        raise ValueError("Mismatched context and model indexes")
    profile = build["profile"]
    batch = catalog["profiles"][profile]
    file_key = ":".join(f["sha256"] for f in build["files"])
    pairs = data["separate"].get(file_key, data["profiles"][profile])
    if set(pairs) not in (set(FORMATS), set(PAIRS)):
        raise ValueError("Unsupported cache plans")
    decoded = {}

    def values(i):
        if type(i) is not int or not 0 <= i < len(data["series"]):
            raise ValueError("Invalid context series index")
        if i not in decoded:
            decoded[i] = decode(data["series"][i], n)
        return decoded[i]

    for pair in PAIRS:
        if pair not in pairs:
            continue
        state, work, chat = map(values, pairs[pair])
        for length, cost in batch.get(pair, {}).items():
            idx = (int(length) - FIRST) // STEP
            if [state[idx], work[idx]] != cost:
                raise ValueError("Catalog allocation mismatch")
        yield pair, state, chat if mode == "chat" else work


def split(pair):
    key, _, value = pair.partition(":")
    return key, value or key


def command(build, pair, n, mode):
    file = build["files"][0]["path"].split("/")[-1]
    if not (
        re.fullmatch(r"[A-Za-z0-9_][a-zA-Z0-9_.-]*\.gguf", file)
        and pair in PAIRS
        and mode in ("batch", "chat")
        and type(n) is int
        and FIRST <= n <= min(build["context_limit"], LAST)
        and n % STEP == 0
    ):
        raise ValueError("Invalid launch options")
    key, value = split(pair)
    binary, extra = (
        ("llama-cli", " -np 1")
        if mode == "chat"
        else ("llama-perplexity", ' -f "$CORPUS" --chunks 1')
    )
    return (
        f"{binary} --offline -m ./{file} --fit off -ngl 0 -fa on -t 2 -tb 2 -c {n} "
        f"-b 512 -ub 128 -ctk {key} -ctv {value}{extra}"
    )


def outputs(mode, vocab, n):
    """Return output bytes and copied logit bytes. The latter exclude unused capacity."""
    row = 4 * vocab
    if mode == "batch":
        return 512 * row, (n // 2) * row
    return (row if mode == "chat" else 0), 0


def inspect_pair(build, pair, state, work, available, mode, n, vocab):
    """Check all aligned lengths. A larger graph can sometimes use less scratch."""
    totals = [
        build["model_bytes"] + s + w + sum(outputs(mode, vocab, FIRST + i * STEP))
        for i, (s, w) in enumerate(zip(state, work, strict=True))
    ]
    maximum = max((i for i, t in enumerate(totals) if t <= available), default=None)
    least = min(range(len(totals)), key=totals.__getitem__)
    index = (n - FIRST) // STEP if n else (maximum if maximum is not None else least)
    size = FIRST + STEP * index
    fits = totals[index] <= available
    output, copied = outputs(mode, vocab, size)
    edge = min(index, len(state) - 2)
    slope = None if edge < 0 else (state[edge + 1] - state[edge]) / STEP
    k, v = split(pair)
    return {
        "key_type": k,
        "value_type": v,
        "max_tokens": FIRST + STEP * maximum if maximum is not None else None,
        "noncontiguous_fit": maximum is not None
        and any(t > available for t in totals[:maximum]),
        "context_tokens": size,
        "context_bytes": state[index],
        "compute_bytes": work[index],
        "min_corpus_tokens": 2 * size if mode == "batch" else None,
        "output_bytes": output,
        "copied_logits_bytes": copied,
        "logits_capacity_bytes": 2 * copied,
        "total_bytes": totals[index],
        "spare_bytes": available - totals[index],
        "fits": fits,
        "context_bytes_per_token": slope,
        "slope_interval": [FIRST + STEP * edge, FIRST + STEP * (edge + 1)]
        if edge >= 0
        else None,
        "command": command(build, pair, size, mode)
        if fits and mode != "library"
        else None,
    }


def lengths(text):
    if not re.fullmatch(r"[0-9]{1,6}[kK]?", text):
        raise argparse.ArgumentTypeError("Use a token count or a size such as 32K")
    n = int(text[:-1]) * 1024 if text.lower().endswith("k") else int(text)
    if not FIRST <= n <= LAST:
        raise argparse.ArgumentTypeError("Use 2,048 to 262,144 tokens")
    return n


def options(argv, prog, detect):
    p = argparse.ArgumentParser(prog=prog, description=__doc__, allow_abbrev=False)
    p.add_argument(
        "model",
        metavar="OWNER/REPO:QUANT",
        help="GGUF file link or exact indexed build, e.g. unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-IQ3_XXS",
    )
    p.add_argument(
        "-m",
        "--memory",
        "--ram",
        type=float,
        required=detect is None,
        help="total RAM in GiB" + (" (default: detect locally)" if detect else ""),
    )
    p.add_argument(
        "--reserve",
        type=float,
        help="GiB kept free for other apps and overhead (default: up to 3)",
    )
    p.add_argument(
        "-c",
        "--context",
        "--ctx",
        type=lengths,
        help="tokens, rounded up to a multiple of 256 (default: longest for each pair)",
    )
    p.add_argument(
        "--mode",
        choices=("chat", "batch", "library"),
        default="chat",
        help="one llama-cli chat, stock llama-perplexity b13638 (batch), or library buffers only",
    )
    p.add_argument(
        "--kv",
        type=str.lower,
        choices=PAIRS,
        help="one cache pair, keys first (default: compare all supported)",
    )
    p.add_argument("--offline", action="store_true", help="only use cached indexes")
    out = p.add_mutually_exclusive_group()
    out.add_argument(
        "--json",
        action="store_true",
        help="report settings, results, commands and interactive link as JSON",
    )
    out.add_argument(
        "--command",
        action="store_true",
        help="only show the local command for --kv if it fits",
    )
    out.add_argument(
        "--csv", action="store_true", help="write every planned length as CSV"
    )
    a = p.parse_args(argv)
    if a.command and a.mode == "library":
        p.error("Library buffers alone cannot determine a launch command.")
    if a.command and not a.kv:
        p.error("--command requires one --kv pair")
    if a.csv and a.context:
        p.error("--csv covers all lengths. Omit --context.")
    if a.memory is None:
        a.memory = detect()
    if not 1 <= a.memory <= 2048:
        p.error("choose between 1 and 2048 GiB with --memory")
    if a.reserve is None:
        a.reserve = min(3, math.floor(a.memory * 2) / 4)
    if not 0 <= a.reserve < a.memory or not all(
        (4 * float(n)).is_integer() for n in (a.memory, a.reserve)
    ):
        p.error("use 0.25 GiB steps and reserve less than total RAM")
    a.offline |= os.environ.get("HF_HUB_OFFLINE", "").upper() in {
        "1",
        "YES",
        "ON",
        "TRUE",
    }
    return a


def evaluate(source, build, catalog, data, args):
    available = int((args.memory - args.reserve) * GIB)
    cap = min(LAST, build["context_limit"]) // STEP * STEP
    if args.context and args.context > cap:
        raise ValueError(f"This file has plans through {cap:,} tokens")
    n = (args.context + STEP - 1) // STEP * STEP if args.context else None
    pairs = {
        k: (s, w)
        for k, s, w in allocations(catalog, data, build, args.mode)
        if not args.kv or args.kv == k
    }
    if not pairs:
        raise ValueError("This model requires matching key and value formats")
    vocab = data["vocab_counts"][build["profile"]]
    rows = [
        inspect_pair(build, key, s, w, available, args.mode, n, vocab)
        for key, (s, w) in pairs.items()
    ]
    params = {
        "repo": source["repo"],
        "quant": build["quant"],
        "ram": f"{args.memory:g}",
        "keep": f"{args.reserve:g}",
        "mode": args.mode,
        "pair": args.kv or "f16",
    }
    if n:
        params["ctx"] = n
    result = {
        "repo": source["repo"],
        "revision": source["revision"],
        "quant": build["quant"],
        "model_bytes": build["model_bytes"],
        "build_specific": ":".join(f["sha256"] for f in build["files"])
        in data["separate"],
        "files": build["files"],
        "mode": args.mode,
        "memory_gib": args.memory,
        "reserve_gib": args.reserve,
        "available_bytes": available,
        "requested_tokens": args.context,
        "vocab_tokens": vocab,
        "grid_max_tokens": cap,
        "file_limit_tokens": build["context_limit"],
        "results": rows,
        "url": SITE + "#" + urlencode(params),
        "snapshot": catalog["snapshot"],
        "llama_cpp": catalog["llama_cpp"],
    }
    return result, pairs


def write_csv(result, pairs):
    stream = csv.writer(sys.stdout, lineterminator="\n")
    stream.writerow(
        [
            "repo_id",
            "revision",
            "quant",
            "mode",
            "context_tokens",
            "key_type",
            "value_type",
            "model_bytes",
            "context_bytes",
            "compute_bytes",
            "vocab_tokens",
            "output_bytes",
            "copied_logits_bytes",
            "logits_capacity_bytes",
            "total_bytes",
            "available_bytes",
            "spare_bytes",
            "largest_planned_tokens",
        ]
    )
    weights, available = result["model_bytes"], result["available_bytes"]
    for (state, work), row in zip(pairs.values(), result["results"], strict=True):
        for i, (s, w) in enumerate(zip(state, work, strict=True)):
            output, copied = outputs(
                result["mode"], result["vocab_tokens"], FIRST + i * STEP
            )
            total = weights + s + w + output + copied
            stream.writerow(
                [
                    result["repo"],
                    result["revision"],
                    result["quant"],
                    result["mode"],
                    FIRST + i * STEP,
                    row["key_type"],
                    row["value_type"],
                    weights,
                    s,
                    w,
                    result["vocab_tokens"],
                    output,
                    copied,
                    2 * copied,
                    total,
                    available,
                    available - total,
                    row["max_tokens"],
                ]
            )


def show(result):
    rows = result["results"]
    print(
        f"{result['repo']}:{result['quant']} · {result['mode']} · CPU · {result['available_bytes'] / GIB:g} GiB available"
    )
    print(
        f"Grid through {result['grid_max_tokens']:,} tokens · 256-token steps · weights {result['model_bytes'] / GIB:.2f} GiB"
    )
    if (
        result["requested_tokens"]
        and result["requested_tokens"] != rows[0]["context_tokens"]
    ):
        print(
            f"Rounded {result['requested_tokens']:,} up to {rows[0]['context_tokens']:,} tokens."
        )
    print(
        "Keys / values     Longest    Checked   Context    Compute     Scores      Total      Spare"
    )
    for r in rows:
        label = r["key_type"] + " / " + r["value_type"]
        vals = "".join(
            f"{x / GIB:11.4f}"
            for x in (
                r["context_bytes"],
                r["compute_bytes"],
                r["output_bytes"] + r["copied_logits_bytes"],
                r["total_bytes"],
                r["spare_bytes"],
            )
        )
        print(
            f"{label:<14}{r['max_tokens'] or 'none':>11}{r['context_tokens']:>11}"
            + vals
        )
    if result["requested_tokens"]:
        print(
            "Memory in GiB. Negative spare memory means the requested length is over budget."
        )
    else:
        print(
            "Memory in GiB. If no length fits, Checked shows the smallest memory plan."
        )
    if result["mode"] == "batch":
        print(
            "Totals include 512 output rows and the scores copied by llama-perplexity b13638. It reserves twice the copied size in virtual memory."
        )
    elif result["mode"] == "library":
        print(
            "Library buffers only, as in the main picker. Use --mode chat or --mode batch for an actual command."
        )
    else:
        print("Chat totals include one output row.")
    if any(r["noncontiguous_fit"] for r in rows):
        print(
            "Some shorter lengths exceed the budget. Check a specific length with --context."
        )
    if result["file_limit_tokens"] > result["grid_max_tokens"]:
        print("The file declares a longer context than the last aligned plan.")
    if len(rows) == 1 and rows[0]["command"]:
        print("Run from the folder containing all parts of this build.")
        if result["mode"] == "batch":
            print(
                f"Set CORPUS to a local file with at least {rows[0]['min_corpus_tokens']:,} tokens for this tokenizer."
            )
        print(rows[0]["command"])
    print(
        "These CPU buffers exclude runtime overhead. Peak RAM and answer quality can vary."
    )
    print(result["url"])


def main(argv=None, *, prog="which-gguf-context", detect=None):
    args = options(argv, prog, detect)
    try:
        catalog = plans.load_index(args.offline)
        source, build = resolve(catalog, args.model)
        data = load(args.offline)
        result, pairs = evaluate(source, build, catalog, data, args)
        success = any(r["fits"] for r in result["results"])
        if args.csv:
            write_csv(result, pairs)
        elif args.json:
            print(json.dumps(result, indent=2, allow_nan=False))
        elif args.command:
            if success:
                print(result["results"][0]["command"])
        else:
            show(result)
        return 0 if success else 1
    except (OSError, ValueError) as error:
        print(f"{prog}: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
