"""Replay b13638 host memory plans with the bundled Engram shard absent."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

import requests
from convert import FINAL, HEADER, REPO, REVISION, digest, header, require

HERE = Path(__file__).parent
MANIFEST = "7c236d91d4af1a3fc876fcf33ad5ab6fd65216cf90e7e8bd573ce2d93675a9aa"
FIT = "1d5db73cc64324b95fe58cbf09a8d4d7c33996ebe0b121179dd3004bbef6ffa0"
CONTEXTS = tuple(1 << i for i in range(13, 21))
CACHES = ("f16", "q8_0", "q4_0")
FLAGS = [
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
    "128",
]


def sources():
    path = HERE / "manifest.json"
    require(digest(path) == MANIFEST, "Unexpected source list")
    src = json.loads(path.read_bytes())
    require(src["repo"] == REPO and src["revision"] == REVISION, "Unexpected revision")
    return src


def prefix(folder, item):
    cache = folder / item["sha256"]
    n, size = item["header_bytes"], item["bytes"]
    require(0 < n <= min(size, 6_000_000) and not cache.is_symlink(), "Invalid header")
    if not cache.exists():
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/" + item["path"]
        try:
            with requests.get(
                url,
                headers={"Range": f"bytes=0-{n - 1}", "Accept-Encoding": "identity"},
                stream=True,
                timeout=(15, 60),
            ) as r:
                require(
                    r.status_code == 206
                    and r.headers.get("Content-Range") == f"bytes 0-{n - 1}/{size}",
                    "Unexpected header range",
                )
                data = r.raw.read(n + 1)
        except requests.RequestException:
            raise OSError(
                "Header download interrupted. Rerun with the same cache."
            ) from None
        require(
            len(data) == n
            and hashlib.sha256(data).hexdigest() == item["header_sha256"],
            "Incorrect header",
        )
        with cache.open("xb") as f:
            f.write(data)
    require(
        cache.stat().st_size == n and digest(cache) == item["header_sha256"],
        "Incorrect cached header",
    )
    return cache.read_bytes()


def sparse(folder, cache, item):
    path = folder / Path(item["path"]).name
    data = prefix(cache, item)
    with path.open("xb") as f:
        f.write(data)
        f.truncate(item["bytes"])
    return path


def measure(binary, model, alternate, ctx, kind):
    cmd = [binary, "-m", model]
    if alternate:
        cmd.extend(["--ple", alternate])
    cmd.extend([*FLAGS, "-c", str(ctx), "-ctk", kind, "-ctv", kind])
    result = subprocess.run(cmd, capture_output=True, timeout=90, check=False)
    matched = re.fullmatch(rb"Host ([0-9]+) ([0-9]+) ([0-9]+)\s*", result.stdout)
    require(
        result.returncode == 0 and matched,
        f"No CPU plan for {model.name}, {ctx} tokens and {kind}",
    )
    model_mib, context_mib, compute_mib = map(int, matched.groups())
    require(min(model_mib, context_mib, compute_mib) > 0, "Empty allocation")
    return {
        "model_mib": model_mib,
        "context_mib": context_mib,
        "compute_mib": compute_mib,
        "total_mib": model_mib + context_mib + compute_mib,
    }


def run(binary, cache, table, output):
    src = sources()
    require(digest(binary) == FIT, "Use b13638 llama-fit-params for Linux x64")
    require(not output.exists() and not output.is_symlink(), "Use a fresh output")
    cache.mkdir(exist_ok=True, parents=True)
    if table is not None:
        require(
            table.is_file() and table.stat().st_size == FINAL,
            "Use the final standalone output",
        )
        with table.open("rb") as f:
            require(
                f.read(HEADER) == header(prefix(cache, src["tables"]["MXFP8"])),
                "Incorrect PTQ1_0 header",
            )
        meta = json.loads((table.parent / "conversion.json").read_bytes())
        require(meta["output_sha256"] == digest(table), "Run the full conversion first")
    rows = []
    for quant, build in src["builds"].items():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            folder = Path(tmp)
            parts = build["parts"]
            skip = build["slot"] - 1
            keep = [part for j, part in enumerate(parts) if j != skip]
            local = [sparse(folder, cache, item) for item in keep]
            first = local[0]
            missing = folder / Path(parts[skip]["path"]).name
            require(not missing.exists(), "The bundled table should be absent")
            original = sum(f["bytes"] for f in parts)
            main = original - parts[skip]["bytes"]
            if table is not None:
                choices = {"PTQ1_0": table}
            else:
                choices = {
                    code: sparse(folder, cache, t)
                    for code, t in src["tables"].items()
                    if code != "MXFP8"
                }
            for code, path in choices.items():
                target_bytes = main + path.stat().st_size
                baseline = {}
                for ctx, kind in itertools.product(CONTEXTS, CACHES):
                    metrics = measure(binary, first, path, ctx, kind)
                    require(
                        abs(metrics["model_mib"] * 2**20 - target_bytes) < 10_000_000,
                        "Unexpected model memory",
                    )
                    rows.append(
                        {
                            "quant": quant,
                            "engram": code,
                            "context_tokens": ctx,
                            "cache": kind,
                            "bundled": build["table"],
                            "skip_part": skip + 1,
                            "total_parts": len(parts),
                            "original_bytes": original,
                            "main_bytes": main,
                            "table_bytes": path.stat().st_size,
                            "download_bytes": target_bytes,
                            **metrics,
                        }
                    )
                    if code == build["table"]:
                        baseline[ctx, kind] = metrics
                if baseline:
                    # Check the corresponding original numbered layout separately.
                    # Remove only this disposable sparse fixture before the next swap.
                    bundled = sparse(folder, cache, parts[skip])
                    for ctx, kind in [(8192, "f16"), (1048576, "q4_0")]:
                        require(
                            measure(binary, first, None, ctx, kind)
                            == baseline[ctx, kind],
                            "Bundled and swapped plans disagree",
                        )
                    bundled.unlink()
                require(not missing.exists(), "Original shard unexpectedly present")
                print(quant, code, len(rows), "plans", flush=True)
    require(
        len(rows)
        == len(src["builds"]) * (1 if table else 5) * len(CONTEXTS) * len(CACHES),
        "Incomplete sweep",
    )
    with output.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("binary", type=Path)
    cli.add_argument("cache", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument(
        "--ptq", type=Path, help="Measure the actual converted table separately"
    )
    args = cli.parse_args()
    os.umask(0o077)
    run(args.binary, args.cache, args.ptq, args.output)
