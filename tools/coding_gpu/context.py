"""Read the actual K and V formats from verbose CPU planner logs at 262,144 tokens.

With no output path, print a comparison for one --only selection. To export the
full table, pass a new .csv file. A CPU-only llama-fit-params build is needed.
"""

import argparse
import csv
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
ROOT = HERE.parents[1]
BUNDLED = HERE.is_file() and zipfile.is_zipfile(HERE)
if not BUNDLED:
    sys.path.insert(0, str(HERE))
import fit

CONTEXT = 262144
FIELDS = [
    "repo_id",
    "quant",
    "revision",
    "context",
    "cache_k",
    "cache_v",
    "host_model_mib",
    "context_mib",
    "compute_mib",
    "binary_sha256",
    "reported_k",
    "reported_v",
    "kv_mib",
    "recurrent_mib",
    "cache_lines",
]


KV_LINE = re.compile(
    r"llama_kv_cache: size = ([0-9.]+) MiB \((\d+) cells, (\d+) layers, 1/1 seqs\), "
    r"K \(([a-z0-9_]+)\): ([0-9.]+) MiB, V \(([a-z0-9_]+)\): ([0-9.]+) MiB"
)
STATE_LINE = re.compile(
    r"llama_memory_recurrent: size = ([0-9.]+) MiB \(\d+ cells, \d+ layers, "
    r"1 seqs \d+ rs_seq\), R \(f32\): [0-9.]+ MiB, S \(f32\): [0-9.]+ MiB, P \(f32\): [0-9.]+ MiB"
)


def details(stderr):
    """Keep only validated cache summaries. Discard paths, timestamps and other logs."""
    lines = []
    formats = set()
    kv_mib = state_mib = 0.0
    for raw in stderr.splitlines():
        start = re.search(rb"llama_(kv_cache|memory_recurrent): size =", raw)
        if not start:
            continue
        line = " ".join(raw[start.start() :].decode("ascii").split()).replace("( ", "(")
        if row := KV_LINE.fullmatch(line):
            size, cells, layers, key, k, value, v = row.groups()
            if abs(float(size) - float(k) - float(v)) > 0.02 or int(cells) < 1:
                raise ValueError("Check K and V sizes")
            if int(layers) > 0:
                formats.add((key, value))
            kv_mib += float(size)
        elif row := STATE_LINE.fullmatch(line):
            state_mib += float(row.group(1))
        else:
            raise ValueError("Unexpected cache log format")
        lines.append(line)
    if len(formats) != 1 or not kv_mib:
        raise ValueError("Could not verify a single pair of cache formats")
    key, value = formats.pop()
    return [key, value, f"{kv_mib:.2f}", f"{state_mib:.2f}", "\n".join(lines)]


def run(binary, paths, kv):
    cmd = [
        binary,
        "--offline",
        "--verbose",
        "--fit-print",
        "on",
        "-m",
        paths[0],
        "-ngl",
        "0",
        "--fit",
        "off",
        "--repack",
        "-c",
        str(CONTEXT),
        "-fa",
        "on",
        "-b",
        "512",
        "-ub",
        "128",
        "-t",
        "2",
        "-tb",
        "2",
    ]
    if kv != "default":
        cmd.extend(["-ctk", kv, "-ctv", kv])
    if len(paths) == 2:
        cmd.extend(["--ple", paths[1]])
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("LLAMA_", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"))
    }
    env.update(HOME=str(paths[0].parent), HF_HUB_OFFLINE="1")
    out = subprocess.run(
        cmd,
        cwd=paths[0].parent,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=120,
        env=env,
        check=True,
    )
    row = re.fullmatch(rb"Host\s+(\d+)\s+(\d+)\s+(\d+)\s*", out.stdout)
    if not row:
        raise ValueError("Expected one CPU allocation row. Use a CPU-only build.")
    return [*[int(n) for n in row.groups()], *details(out.stderr)]


def check(binary, key=None, legacy=False):
    if BUNDLED:
        with zipfile.ZipFile(HERE) as source:
            raw = json.loads(source.read("plans.json"))
    else:
        raw = json.loads((ROOT / "docs/coding-models/plans.json").read_bytes())
    specs = {
        src["repo"] + ":" + item["quant"]: (src, item)
        for src in raw["sources"]
        for item in src["variants"]
    }
    models, archive = fit.catalog()
    if models.keys() != specs.keys() or (key and key not in models):
        raise ValueError("Check model names against this release")
    program = hashlib.sha256(binary.read_bytes()).hexdigest()
    for name, build in models.items():
        if key and name != key:
            continue
        if legacy and build["architecture"] == "nemochonk":
            if key:
                raise ValueError("NemoChonk needs a more recent llama.cpp")
            continue
        src, item = specs[name]
        if src["revision"] != build["revision"] or item["context_limit"] < CONTEXT:
            raise ValueError("Check revision and context")
        profile = raw["profiles"][item["profile"]]
        with tempfile.TemporaryDirectory(prefix="check-context-") as tmp:
            paths = fit.materialize(Path(tmp), build, archive)
            initial = None
            for kv in ("default", *fit.CACHES):
                values = run(binary, paths, kv)
                if kv == "default":
                    initial = values
                elif kv == "f16" and values != initial:
                    raise ValueError(f"{name} default plan differs from F16")
                # The CLI presents whole MiB, and omits the repacking buffer.
                requested = "f16" if kv == "default" else kv
                expected = profile[requested][str(CONTEXT)][0] // (2**20)
                if values[3:5] != [requested, requested]:
                    raise ValueError(f"{name} {kv} flags differ from reported formats")
                if values[1] != expected:
                    raise ValueError(
                        f"{name} {kv} context {values[1]} vs {expected} MiB"
                    )
                yield [
                    build["repo"],
                    build["quant"],
                    build["revision"],
                    CONTEXT,
                    kv,
                    kv,
                    *values[:3],
                    program,
                    *values[3:],
                ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-params", default="llama-fit-params")
    parser.add_argument(
        "--b13119",
        action="store_true",
        help="Skip the two unsupported NemoChonk files on b13119",
    )
    parser.add_argument(
        "--only", help="One owner/repo:quant from coding-fit.pyz --list"
    )
    parser.add_argument("output", type=Path, nargs="?", help="New CSV file")
    args = parser.parse_args()
    binary = shutil.which(args.fit_params)
    if not binary:
        parser.error("Provide --fit-params pointing to a CPU llama-fit-params binary")
    if not args.output and not args.only:
        parser.error("Choose --only owner/repo:quant or pass a new CSV path")
    if args.output and args.output.exists():
        parser.error("Use a new output file")
    try:
        rows = list(check(Path(binary).resolve(), args.only, args.b13119))
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))
    if args.output is None:
        print(f"{args.only} at {CONTEXT:,} tokens, one slot")
        print("Requested      K       V   Context MiB   KV MiB   Recurrent MiB")
        for record in rows:
            item = dict(zip(FIELDS, record, strict=True))
            print(
                f"{item['cache_k']:10}{item['reported_k']:>6}{item['reported_v']:>8}"
                f"{item['context_mib']:>14}{item['kv_mib']:>10}{item['recurrent_mib']:>16}"
            )
        print(
            "Context includes other buffers. KV and recurrent sizes are rounded log entries."
        )
        print("Cache lines with both type flags omitted")
        print(rows[0][-1])
        return
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(rows)
    print(f"{len(rows)} CPU checks across {len(rows) // 4} builds")


if __name__ == "__main__":
    main()
