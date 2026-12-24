"""Compare llama.cpp KV formats on your own GGUF and text, entirely offline."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

TYPES = ("f16", "q8_0", "q4_0")
SWAP = (("f16", "f16"), ("q8_0", "q4_0"), ("q4_0", "q8_0"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inputs(model, text):
    """Keep lexical shard paths, including symlinks in a local Hub snapshot."""
    split = re.fullmatch(r"(.+)-(\d{5})-of-(\d{5})\.gguf", model.name)
    if split:
        stem, first, count = split.groups()
        require(first == "00001" and int(count) > 0, "Select the first GGUF part.")
        files = [
            model.with_name(f"{stem}-{i:05d}-of-{count}.gguf")
            for i in range(1, int(count) + 1)
        ]
    else:
        files = [model]
    for path in files:
        require(path.is_file(), "Cannot find the model or one of its parts.")
        with path.open("rb") as f:
            require(f.read(4) == b"GGUF", "A model file has no GGUF header.")
    require(
        text.is_file() and text.stat().st_size, "Supply a local, nonempty text file."
    )
    with text.open("rb") as f:
        require(f.read(4) != b"GGUF", "The second argument should be plain text.")
    return [*files, text]


def stamp(files):
    return [
        (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns) for s in map(Path.stat, files)
    ]


def parse(log, k, v, ctx, chunks, threads):
    """Accept only the requested cache types, sequence count and complete sample."""
    for name, value in (
        ("n_ctx", ctx),
        ("n_batch", 512),
        ("n_ubatch", 128),
        ("n_seq_max", 1),
        ("flash_attn", "enabled"),
    ):
        active = re.findall(rf"llama_context: {name}\s*=\s*(\S+)", log)
        require(
            active == [str(value)], f"Could not verify {name} in the evaluator log."
        )
    require(
        f"n_threads = {threads} (n_threads_batch = {threads})" in log,
        "Unexpected thread count.",
    )
    allocations = re.findall(
        r"llama_kv_cache: size =\s*([\d.]+) MiB [^\n]+?"
        r"K \((\w+)\):\s*([\d.]+) MiB, V \((\w+)\):\s*([\d.]+) MiB",
        log,
    )
    require(
        allocations and len(allocations) == log.count("llama_kv_cache: size ="),
        "This build did not report recognizable KV buffers.",
    )
    require(
        all((left, right) == (k, v) for _, left, _, right, _ in allocations),
        "The loaded cache differs from the requested formats.",
    )
    sizes = [float(size) for size, *_ in allocations]
    for total, _, left, _, right in allocations:
        require(
            abs(float(total) - float(left) - float(right)) <= 0.015001,
            "Reported K and V sizes do not match the cache allocation.",
        )
    require(all(math.isfinite(n) and n > 0 for n in sizes), "Missing cache allocation.")
    expected = f"calculating perplexity over {chunks} chunks, n_ctx={ctx}, batch_size=512, n_seq=1"
    require(
        log.count(expected) == 1,
        f"Use a longer text with at least {chunks * ctx:,} tokens.",
    )
    points = re.findall(r"\[(\d+)\](\d+\.\d{4}),", log)
    require(
        [int(i) for i, _ in points] == list(range(1, chunks + 1)),
        "Incomplete chunk sequence.",
    )
    cumulative = [float(p) for _, p in points]
    require(
        all(math.isfinite(p) and p >= 1 for p in cumulative),
        "Nonfinite or invalid perplexity.",
    )
    require(
        re.findall(r"Final estimate: PPL = (\d+\.\d{4}) \+/-", log) == [points[-1][1]],
        "Missing or inconsistent final perplexity.",
    )
    return {
        "key_type": k,
        "value_type": v,
        "kv_mib": round(math.fsum(sizes), 2),
        "ppl": cumulative[-1],
        "cumulative_ppl": cumulative,
    }


def arguments(model, text, context, chunks, threads, no_repack=False):
    """Use one sequence and fixed batch sizes for every layout."""
    flags = [
        "--offline",
        "-m",
        model,
        "-f",
        text,
        "--fit",
        "off",
        "-ngl",
        "0",
        "-fa",
        "on",
        "-t",
        str(threads),
        "-tb",
        str(threads),
        "-c",
        str(context),
        "-b",
        "512",
        "-ub",
        "128",
        "--chunks",
        str(chunks),
        "--verbosity",
        "4",
        "--log-colors",
        "off",
    ]
    if no_repack:
        flags.append("--no-repack")
    return flags


def run(args):
    binary = shutil.which(args.binary)
    require(binary, "Install llama-perplexity or give its path with --binary.")
    binary = Path(binary).absolute()
    files = inputs(args.model, args.text)
    original = stamp([*files, binary])
    # Avoid inheriting llama.cpp settings that can override the experiment or log prompts.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "HF_"))}
    env.update(HF_HUB_OFFLINE="1", LC_ALL="C", OMP_NUM_THREADS=str(args.threads))

    def invoke(flags):
        return subprocess.run(
            [binary, *flags],
            check=False,
            stdin=subprocess.DEVNULL,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
        )

    version = invoke(["--version"])
    build = re.search(r"build (\d+), commit ([a-f0-9]{7,40})\b", version.stdout)
    require(
        version.returncode == 0, "Cannot start llama-perplexity. Check its libraries."
    )
    flags = arguments(
        args.model, args.text, args.context, args.chunks, args.threads, args.no_repack
    )
    pairs = list(itertools.product(TYPES, repeat=2)) if args.grid else SWAP
    rows = []
    for i, (k, v) in enumerate(pairs, 1):
        print(f"[{i}/{len(pairs)}] {k} keys, {v} values", file=sys.stderr, flush=True)
        proc = invoke([*flags, "-ctk", k, "-ctv", v])
        require(
            stamp([*files, binary]) == original,
            "A local input changed during the comparison.",
        )
        if "tokens to evaluate perplexity" in proc.stdout:
            raise ValueError(
                f"Supply at least {args.chunks * args.context:,} tokens of text."
            )
        if "does not support different K (" in proc.stdout:
            raise ValueError(
                "This model requires matching key and value types in this build."
            )
        require(
            proc.returncode == 0,
            f"llama-perplexity exited with code {proc.returncode} on {k}/{v}.",
        )
        require(
            not args.no_repack or "CPU_REPACK model buffer" not in proc.stdout,
            "The backend repacked weights despite --no-repack.",
        )
        row = parse(proc.stdout, k, v, args.context, args.chunks, args.threads)
        row["relative_ppl"] = row["ppl"] / rows[0]["ppl"] if rows else 1.0
        rows.append(row)
    return {
        "build": int(build[1]) if build else None,
        "commit": build[2] if build else None,
        "context_tokens": args.context,
        "chunks": args.chunks,
        "threads": args.threads,
        "no_repack": args.no_repack,
        "predictions_per_setting": args.chunks * (args.context // 2 - 1),
        "results": rows,
    }


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("model", type=Path, help="Local GGUF or the first of its parts")
    cli.add_argument(
        "text", type=Path, help="Local plain text, at least context × chunks tokens"
    )
    cli.add_argument(
        "--binary",
        default="llama-perplexity",
        help="Path to llama-perplexity (tested on b13638)",
    )
    cli.add_argument(
        "--context", "-c", type=int, default=512, choices=(512, 1024, 2048, 4096, 8192)
    )
    cli.add_argument(
        "--chunks", type=int, default=2, help="Number of passages (default 2)"
    )
    cli.add_argument("--threads", "-t", type=int, default=2)
    cli.add_argument(
        "--no-repack",
        action="store_true",
        help="Disable CPU weight repacking to reduce startup memory on large models",
    )
    cli.add_argument(
        "--grid",
        action="store_true",
        help="All nine pairs instead of F16 and the two swaps",
    )
    cli.add_argument(
        "--json", action="store_true", help="Aggregate readings without paths or text"
    )
    args = cli.parse_args(argv)
    if args.chunks < 2 or args.threads < 1:
        cli.error("Use at least two chunks and one thread.")
    args.model, args.text = args.model.absolute(), args.text.absolute()
    try:
        report = run(args)
    except ValueError as exc:
        print(f"kv-check: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(
            f"kv-check: local file or process error ({exc.strerror}).", file=sys.stderr
        )
        return 1
    except KeyboardInterrupt:
        return 130
    if args.json:
        print(json.dumps(report, allow_nan=False, indent=2))
        return 0
    print(
        f"\n{report['predictions_per_setting']:,} predictions per setting at {args.context:,} tokens"
    )
    print("Keys    Values      KV MiB   Perplexity    vs F16")
    for row in report["results"]:
        print(
            f"{row['key_type']:<8}{row['value_type']:<8}{row['kv_mib']:10.2f}"
            f"{row['ppl']:13.4f}{row['relative_ppl']:10.4f}x"
        )
    print(
        "\nLower perplexity means higher probability assigned to the next tokens in this text."
    )
    print(
        "KV MiB sums rounded cache sizes. Rotation, recurrent state, weights and compute are separate."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
