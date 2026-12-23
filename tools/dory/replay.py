"""Plan Dory 2.0 on a CPU using only the pinned GGUF headers."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
MANIFEST = "05f59f261cd2684aebd3e915e814b6aca6d4ad6e3a125f976661805eb1fe74bc"
MODES = ("per_loop", "last_loop")
BLOCK = {"f16": 64, "q8_0": 34, "q4_0": 18}  # Bytes for 32 values.
WINDOWS = tuple(2**n for n in range(11, 19))
CASES = tuple(itertools.product(range(1, 5), MODES, WINDOWS, BLOCK))
LIMITS = ["prlimit", "--as=2768240640", "--cpu=340", "--core=0", "--"]
RAW = ("model_bytes", "context_bytes", "compute_bytes", "total_bytes")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def sources():
    data = (ROOT / "manifest.json").read_bytes()
    require(sha(data) == MANIFEST, "Unexpected source list")
    manifest = json.loads(data)
    defaults = {}
    for item in manifest["files"]:
        pair = (item["default_loops"], item["default_mode"])
        require(pair[0] in range(1, 5) and pair[1] in MODES, "Unexpected defaults")
        require(
            defaults.setdefault(item["sha256"], pair) == pair,
            "Conflicting defaults for a single file",
        )
    return manifest


def unique(files):
    seen = set()
    for entry in files:
        if entry["sha256"] not in seen:
            seen.add(entry["sha256"])
            yield entry


def header(folder, item, fetch=False):
    """Read at most the directory, even if a server ignores Range."""
    size = item["header_bytes"]
    cached = folder / item["sha256"]
    require(24 < size < 10_000_000 and not cached.is_symlink(), "Invalid header")
    if cached.exists():
        require(cached.stat().st_size == size, "Incorrect header size")
        data = cached.read_bytes()
    else:
        require(fetch, "No cached header. Pass --fetch to request the missing headers.")
        repo, ref = item["repo"], item["revision"]
        url = f"https://huggingface.co/{repo}/resolve/{ref}/" + item["path"]
        try:
            with requests.get(
                url,
                headers={"Range": f"bytes=0-{size - 1}", "Accept-Encoding": "identity"},
                stream=True,
                timeout=(15, 90),
            ) as response:
                require(
                    response.status_code == 206
                    and response.headers.get("Content-Range")
                    == f"bytes 0-{size - 1}/{item['bytes']}",
                    "Unexpected byte range",
                )
                data = response.raw.read(size + 1)
        except requests.RequestException:
            raise OSError(
                "Header download interrupted. Keep the existing cache."
            ) from None
    require(
        len(data) == size and sha(data) == item["header_sha256"], "Incorrect header"
    )
    if not cached.exists():
        with cached.open("xb") as file:
            file.write(data)
    return data


def sparse(folder, data, item):
    """A temporary file long enough to validate offsets. Never use for inference."""
    path = folder / item["path"]
    with path.open("xb") as file:
        file.write(data)
        file.truncate(item["bytes"])
    return path


def decompose(arch, loops, mode, tokens, cache):
    """Derive every context allocation from dimensions independent of the planner."""
    pattern = arch["layer_pattern"]
    first = arch["input_layer_count"]
    last = first + arch["recurrent_layer_count"]
    outer = pattern[:first] + pattern[last:]
    inner = pattern[first:last]
    require(
        len(pattern) == arch["block_count"] == last + arch["output_layer_count"]
        and set(pattern) == set("M*-"),
        "Unexpected layer layout",
    )
    copies = loops if mode == "per_loop" else 1
    attention = outer.count("*") + copies * inner.count("*")
    recurrent = outer.count("M") + loops * inner.count("M")
    heads = arch["attention.head_count_kv"]
    width = arch["attention.key_length"] + arch["attention.value_length"]
    kv = tokens * heads * width * attention * BLOCK[cache] // 32
    # This fork allocates an F32 rotation matrix for K (128) and V (64)
    # per attention layer with compressed keys and values.
    rotation = 0 if cache == "f16" else attention * 4 * (128**2 + 64**2)
    channels = arch["ssm.inner_size"]
    state = arch["ssm.state_size"]
    m = arch["ssm.householder_count"]
    conv = (arch["ssm.conv_kernel"] - 1) * (
        m * channels + (m + 1) * arch["ssm.group_count"] * state
    )
    return {
        "attention_kv_bytes": kv,
        "rotation_bytes": rotation,
        "recurrent_bytes": recurrent * 4 * (conv + state * channels),
    }


def parse(output, item, arch):
    rows = list(csv.DictReader(io.StringIO(output)))
    require(len(rows) == len(CASES), "Wrong number of plans")
    fixed = item["bytes"] - item["header_bytes"]
    for raw, case in zip(rows, CASES, strict=True):
        loops, mode, ctx, cache = case
        require(
            (int(raw["loops"]), raw["mode"], int(raw["context_tokens"]), raw["cache"])
            == case,
            "Missing or out-of-order plan",
        )
        breakdown = decompose(arch, *case)
        sizes = {k: int(raw[k]) for k in RAW}
        require(sizes["context_bytes"] == sum(breakdown.values()), "Wrong cache size")
        require(
            sizes["model_bytes"] == fixed
            and min(sizes.values()) > 0
            and sum(sizes[k] for k in RAW[:3]) == sizes["total_bytes"],
            f"Wrong size for {item['path']}: {sizes['model_bytes']} versus {fixed}",
        )
        yield {
            "repo_id": item["repo"],
            "revision": item["revision"],
            "path": item["path"],
            "sha256": item["sha256"],
            "file_bytes": item["bytes"],
            "build": item["name"],
            "default_loops": item["default_loops"],
            "loops": loops,
            "mode": mode,
            "context_tokens": ctx,
            "cache": cache,
            **breakdown,
            **sizes,
        }


def measure(program, model, batch=False):
    result = subprocess.run(
        [*LIMITS, program, model, *(["--batch-outputs"] if batch else [])],
        check=False,
        capture_output=True,
        text=True,
        timeout=1200,
    )
    require(result.returncode == 0, f"Planning failed for {model.name}")
    return result.stdout


def fit_check(binary, path, row, defaults=False):
    args = [
        "-m",
        path,
        "--offline",
        "--no-repack",
        "--fit-print",
        "on",
        "-dev",
        "none",
        "-ngl",
        "0",
        "-fa",
        "on",
        "-t",
        "2",
        "-b",
        "512",
        "-ub",
        "512",
        "-c",
        str(row["context_tokens"]),
        "-ctk",
        row["cache"],
        "-ctv",
        row["cache"],
    ]
    if not defaults:
        args += [
            "--override-kv",
            f"dory2.num_loops=int:{row['loops']},dory2.recurrent_kv_cache_mode=str:{row['mode']}",
        ]
    result = subprocess.run(
        [*LIMITS, binary, *args],
        check=False,
        capture_output=True,
        timeout=180,
        text=True,
    )
    match = re.fullmatch(r"Host (\d+) (\d+) (\d+)\s*", result.stdout)
    require(result.returncode == 0 and match, f"Fit check failed for {path.name}")
    actual = tuple(map(int, match.groups()))
    expected = tuple(row[k] // 2**20 for k in RAW[:3])
    require(
        actual == expected,
        f"Fit disagreement on {path.name}, {row['loops']} loops, {row['mode']}, "
        f"{row['context_tokens']} {row['cache']}: {actual} vs {expected}",
    )


def replay(program, directory, output, fetch=False, fit=None, batch=False):
    desc = sources()
    directory.mkdir(parents=True, exist_ok=True)
    require(not output.exists() and not output.is_symlink(), "Use a fresh output")
    examples = {}
    checks = 0
    for item in unique(desc["files"]):
        data = header(directory, item, fetch)
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            path = sparse(Path(tmp), data, item)
            rows = list(
                parse(measure(program, path, batch), item, desc["architecture"])
            )
            if fit:
                for row in rows:
                    fit_check(fit, path, row)
                    checks += 1
                    if (
                        row["loops"] == item["default_loops"]
                        and row["mode"] == item["default_mode"]
                        and row["context_tokens"] == 8192
                        and row["cache"] == "f16"
                    ):
                        fit_check(fit, path, row, defaults=True)
                        checks += 1
            examples[item["sha256"]] = rows
            print(item["repo"].split("/")[0], item["name"], len(rows), flush=True)
    with output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for item in desc["files"]:
            for row in examples[item["sha256"]]:
                require(
                    item["bytes"] == row["file_bytes"]
                    and item["default_loops"] == row["default_loops"],
                    "Inconsistent alias",
                )
                writer.writerow(
                    dict(
                        row,
                        repo_id=item["repo"],
                        revision=item["revision"],
                        path=item["path"],
                        build=item["name"],
                    )
                )
    print(len(examples) * len(CASES), "unique plans,", checks, "fit checks")
    print(sha(output.read_bytes()), output.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("headers", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fetch", action="store_true", help="Request missing headers")
    parser.add_argument(
        "--batch-outputs",
        action="store_true",
        help="Plan for batch-sized output instead of one chat slot",
    )
    parser.add_argument(
        "--fit",
        type=Path,
        help="Check batch output plans against this llama-fit-params binary",
    )
    args = parser.parse_args()
    os.umask(0o077)
    if args.fit and not args.batch_outputs:
        parser.error("--fit requires --batch-outputs")
    binary = args.fit.resolve() if args.fit else None
    replay(
        args.program.resolve(),
        args.headers,
        args.output,
        args.fetch,
        binary,
        args.batch_outputs,
    )


if __name__ == "__main__":
    main()
