"""Verify the bundled Nanbeige plans. Fetch headers only with --replay."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TABLE = ROOT / "docs/nanbeige/plans.js"
EXPECTED = "fe50591c889c2beeb957f0bc39a9bec23783846f"
REPO = "Nanbeige/Nanbeige4.3-3B-GGUF"
QUANTS = ("Q4_K_M", "Q6_K", "Q8_0", "BF16")
SHORT = (4096, 8192, 16384, 24576, 32768)
SIZES = {"f16": 64, "q8_0": 34, "q5_1": 24}
FIELDS = tuple(f"{place}_{field}" for place in ("device", "host") for field in ("weights", "context", "compute"))
HEAD = ("quant", "device", "gpu_layers", "context_tokens", "key", "value", "cache") + FIELDS


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_table():
    audit = json.loads((HERE / "checks.json").read_bytes())
    check(sha(TABLE) == audit["grid"]["sha256"], "Unexpected table digest")
    check(sha(HERE / "plan.cpp") == audit["grid"]["cpp_sha256"], "Unexpected source digest")
    line = TABLE.read_text(encoding="utf-8").splitlines()[0]
    table = json.loads(line.removeprefix("const NanbeigeData = ").removesuffix(";"))
    check(table["repo"] == REPO and table["revision"] == EXPECTED, "Unexpected source")
    check(tuple(table["fields"]) == FIELDS and tuple(table["models"]) == QUANTS, "Unexpected columns")
    return table


def cache_bytes(key, value, slots, tokens):
    # 8 KV heads x 128 elements. Each block contains 32 elements.
    payload = (8 * 128 // 32) * tokens * (SIZES[key] + SIZES[value])
    # b13638 reserves F32 rotation matrices per quantized layer.
    rotations = 0 if key == value == "f16" else (128 * 128 + 64 * 64) * 4
    return slots * (payload + rotations)


def enumerate_plans(table):
    for quant in QUANTS:
        item = table["models"][quant]
        file = item["file"]
        check(file["path"] == f"Nanbeige4.3-3B-{quant}.gguf", "File label mismatch")
        options = ["f16", "q8_0"]
        if quant in ("Q4_K_M", "Q6_K"):
            options.append("q5_1" if quant == "Q4_K_M" else "q8_0/q5_1")
        expected = {
            (n, fmt, mode)
            for mode in ("default", "host", "cpu")
            for n in (SHORT + (65536, 131072, 262144, 524288) if mode == "cpu" else SHORT)
            for fmt in options
        }
        total = None
        for n, fmt, mode, plans in item["series"]:
            check((n, fmt, mode) in expected, "Unexpected or duplicate setting")
            expected.remove((n, fmt, mode))
            key, _, value = fmt.partition("/")
            value = value or key
            cpu = mode == "cpu"
            check(len(plans) == (1 if cpu else 46), "Missing layer settings")
            for count, cols in enumerate(plans):
                check(len(cols) == 6 and all(type(x) is int and x >= 0 for x in cols), "Invalid byte count")
                gpu, gc, work, host, hc, host_work = cols
                slots = max(0, count - 1) if mode == "default" else 0
                check(gc == cache_bytes(key, value, slots, n), "Unexpected device context")
                check(hc == cache_bytes(key, value, 44 - slots, n), "Unexpected host context")
                check((not work) == cpu and host_work > 0 and host > 0, "Invalid buffers")
                total = total or gpu + host
                check(gpu + host == total == file["payload_bytes"], "Unexpected sum of model buffers")
                if count <= 23:
                    check(gpu == (12288 if count else 0), "Unexpected first block placement")
                else:
                    check(gpu > 2**20, "Missing transformer block")
                yield (quant, "none" if cpu else "Vulkan0", count, n, key, value, mode, *cols)
        check(not expected, "Incomplete plan grid")


def export(rows):
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(HEAD)
    writer.writerows(rows)
    return out.getvalue()


def replay(args, table, rows):
    sys.path.insert(0, str(ROOT))
    import which_gguf_device as planner
    import which_gguf_hub as hub

    device = args.replay
    first, last = (0, 0) if device == "none" else (args.first, args.last)
    check(0 <= first <= last <= 45, "Choose 0 through 45")
    item = table["models"][args.quant]["file"]
    build, values = hub.load(f"https://huggingface.co/{REPO}/blob/{EXPECTED}/{item['path']}")
    check(build["parts"] == [item], "GGUF identity or template has changed")
    with tempfile.TemporaryDirectory() as tmp:
        model = planner.prepare(Path(tmp), build, values)
        cmd = [args.plan.resolve(), args.libdir.resolve(), model, device, args.quant, str(first), str(last)]
        proc = subprocess.run(cmd, check=True, text=True, capture_output=True, stdin=subprocess.DEVNULL, timeout=1800)
    actual = []
    for ngl, n, k, v, mode, *values in csv.reader(io.StringIO(proc.stdout)):
        check(mode in ("default", "host"), "Unexpected cache placement")
        actual.append((args.quant, device, int(ngl), int(n), k, v, mode if device != "none" else "cpu", *map(int, values)))
    expected = [r for r in rows if r[:2] == (args.quant, device) and first <= r[2] <= last]
    check(len(actual) == len(expected) and bool(expected), "Wrong number of reports")
    check(len({r[:7] for r in actual}) == len(actual), "Duplicate plan")
    changed = set(actual) - set(expected)
    print(f"{len(actual)} local plans, {len(changed)} different from the reference")
    if changed:
        print("First difference", min(changed))
        print("Backend limits and build settings can change placement.")
    return int(bool(changed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Save a new CSV with byte counts")
    parser.add_argument("--replay", choices=("none", "Vulkan0"), help="Fetch a pinned header and rerun plans")
    parser.add_argument("--plan", type=Path, help="Executable built from plan.cpp")
    parser.add_argument("--libdir", type=Path, help="Directory holding the matching llama.cpp libraries")
    parser.add_argument("--quant", choices=QUANTS, default=QUANTS[0])
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--last", type=int, default=45)
    args = parser.parse_args()
    if args.replay and not (args.libdir and args.plan and args.plan.is_file() and args.libdir.is_dir()):
        parser.error("--replay requires --plan FILE and --libdir DIRECTORY")
    try:
        table = read_table()
        rows = list(enumerate_plans(table))
        check(len(rows) == 4690, "Missing plans")
        print(f"Checked {len(rows):,} plans for {len(QUANTS)} files")
        if args.csv:
            with args.csv.open("x", encoding="utf-8", newline="") as out:
                out.write(export(rows))
        return replay(args, table, rows) if args.replay else 0
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as err:
        parser.exit(1, (str(err) if isinstance(err, ValueError) else "Check the paths, tool versions and backend.") + "\n")


if __name__ == "__main__":
    sys.exit(main())
