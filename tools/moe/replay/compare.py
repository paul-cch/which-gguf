"""Check exported totals against the pinned llama.cpp tuner and the independent recordings."""

from __future__ import annotations

import argparse
import csv
import json
import runpy
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import page
from make_trace import require, sha

SOURCE = "1d98184cde9ab6f58ecb1b67b4ed89dd22c1d5f3d9a18bc86fc1db1ade4088d2"
STEP = "0e42f8edfbd6c24ae370ef10a6a8d68af87eb1b7d474373ed43a67235d91c392"
CPU = "caab82639126113ea2b11d1c576b8bcb19444f91d0c7480ff15aece032dc01bf"
GRANITE = [64, 96, 128, 192, 226, 256, 320, 384, 448, 512, 640, 700]
SHARES = [0, 0.25, 0.5, 0.75, 0.9, 0.95, 1]
LARGE = [1024, 2048, 3072, 4096, 5120, 6144, 8192, 12288]


def run(cli, key, sizes, share):
    cmd = [
        "node",
        str(cli),
        "--format",
        "json",
        "--mib",
        ",".join(map(str, sizes)),
        "--preload",
        "0",
        "--share",
        str(share),
    ]
    if isinstance(key, Path):
        cmd.extend(["--file", str(key)])
    else:
        cmd.extend(["--example", key])
    result = subprocess.run(cmd, check=True, capture_output=True, timeout=90)
    return json.loads(result.stdout)["rows"]


def inkling(trace):
    """The upstream Python reader has no alias map and skips scale strides.
    Fill those two gaps in its input. Only use this with zero CPU share.
    """
    layers, top, groups, records = trace
    require(
        len(groups) == 4 and groups[0].layers == list(range(20)),
        "Unexpected Inkling groups",
    )
    g = groups[0]
    require(g.nb2 == [2985984, 1492992], "Unexpected expert shape")
    g.nb2.extend([4, 4])
    g.expert_bytes = sum(g.nb2)
    require(g.expert_bytes * g.n_expert * len(g.layers) == g.host_bytes, "Check scales")
    return (
        layers,
        top,
        groups,
        [
            (il if il < 24 else 6 + (il - 24) % 12, width, ids)
            for il, width, ids in records
        ],
    )


def compare(ref, cli, temp):
    examples = page.read()
    rows = []
    for name in ["granite", "qwen4-map", "qwen4-tides", "inkling-map", "inkling-tides"]:
        f = temp / (name + ".mct")
        f.write_bytes(examples[name])
        trace = ref["read_trace"](f)
        adapted = name.startswith("inkling-")
        if adapted:
            trace = inkling(trace)
        count = ref["trace_tokens"](trace)
        sizes = GRANITE if name == "granite" else LARGE
        for share in SHARES if name == "granite" else [0]:
            actual = run(cli, name, sizes, share)
            for size, report in zip(sizes, actual, strict=True):
                slots = [
                    ref["n_slots_of"](group, size, 8 if share else 0, 8)
                    for group in trace[2]
                ]
                require(
                    slots == [x["slots"] for x in report["plan"]["groups"]],
                    f"Slot mismatch {name} {size} {share}",
                )
                up, _ = ref["replay"](trace, size, share, 0)
                expected = round(up * count * 2**30)
                total = report["total"]
                require(
                    expected == total["uploaded"],
                    f"Upload mismatch {name} {size} {share}",
                )
                rows.append(
                    {
                        "example": name,
                        "alias_and_scale_map": int(adapted),
                        "budget_mib": size,
                        "cpu_share": share,
                        "slots": sum(slots),
                        "skipped": total["skipped"],
                        "hits": total["hits"],
                        "misses": total["misses"],
                        "cpu_misses": total["cpu"],
                        "copies": total["copies"],
                        "uploaded_bytes": total["uploaded"],
                        "reference_bytes": expected,
                    }
                )
    return rows


def pinned(path, digest, size):
    require(
        path.stat().st_size == size and sha(path.read_bytes()) == digest,
        f"Check {path.name}",
    )
    return path


def extra(ref, cli, folder):
    """Compare only positions and layers shared by all three prompt captures."""
    manifest = json.loads((HERE / "measurements.json").read_bytes())
    base = pinned(folder / "granite.mct", manifest["runs"][0]["trace_sha256"], 122992)
    held = pinned(
        folder / "granite-holdout.mct", manifest["runs"][1]["trace_sha256"], 122992
    )
    require(
        base.read_bytes()[272:] == held.read_bytes()[272:], "Changed holdout lookups"
    )
    step = pinned(folder / "granite-step.mct", STEP, 31732)
    raw = pinned(folder / "granite-cpu.records", CPU, 31680).read_bytes()
    cpu = list(struct.iter_unpack("<11I", raw))
    batched = ref["read_trace"](base)[3]
    single = ref["read_trace"](step)[3]
    require(
        len(cpu) == 720 and len(batched) == 2304 and len(single) == 715,
        "Incomplete captures",
    )
    stats = run(cli, step, [384], 0)[0]["total"]
    require(
        (stats["hits"], stats["misses"], stats["uploaded"]) == (4339, 1381, 1226899456),
        "Check step replay",
    )
    shared = 0
    overlap = {"CPU": [0, 0], "batched": [0, 0]}
    for pos in range(30):
        for layer in range(24 if pos == 29 else 23):
            il, used, ids = single[pos * 23 + layer]
            il2, used2, all_ids = batched[layer]
            cp = cpu[pos * 24 + layer]
            require(
                il == il2 == cp[0] == layer and used == used2 == cp[1] == cp[2] == 8,
                "Different layer order",
            )
            batch = all_ids if layer == 23 else all_ids[8 * pos : 8 * (pos + 1)]
            for name, other in (("CPU", cp[3:]), ("batched", batch)):
                require(len(set(ids)) == len(set(other)) == 8, "Repeated IDs")
                k = len(set(ids).intersection(other))
                overlap[name][0] += int(k == 8)
                overlap[name][1] += k
            shared += 1
    require(
        shared == 691 and overlap == {"CPU": [648, 5485], "batched": [663, 5500]},
        "Check prompt alignment",
    )
    print(
        f"Same 30 input tokens, {shared} shared lookups and {shared * 8} expert selections"
    )
    print("Matching sets and memberships against one-token Vulkan", overlap)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkout", type=Path, help="Trusted llama.cpp checkout at b13638"
    )
    parser.add_argument("--csv", type=Path, help="Write the comparison to a new file")
    parser.add_argument(
        "--recordings",
        type=Path,
        help="Also check the four Granite files from the release",
    )
    parser.add_argument(
        "--cli",
        type=Path,
        default=HERE / "replay.cjs",
        help="Local CLI or standalone bundle",
    )
    args = parser.parse_args()
    src = args.checkout.resolve() / "scripts/moe-cache-tune.py"
    require(sha(src.read_bytes()) == SOURCE, "Use the unmodified b13638 script")
    ref = runpy.run_path(str(src))
    with tempfile.TemporaryDirectory() as temp:
        rows = compare(ref, args.cli, Path(temp))
    plain = sum(not row["alias_and_scale_map"] for row in rows)
    print(
        f"Slots and uploaded bytes agree on {plain} unmodified inputs and {len(rows) - plain} with Inkling metadata restored."
    )
    if args.recordings:
        extra(ref, args.cli, args.recordings)
    if args.csv:
        with args.csv.open("x", encoding="utf-8", newline="") as file:
            table = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
            table.writeheader()
            table.writerows(rows)


if __name__ == "__main__":
    main()
