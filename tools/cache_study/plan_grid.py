"""Replay the published weight-free sizing templates with independent K and V formats."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mtp"))
from snapshot import ROOT, WORK, device, identity, require, snapshot  # noqa: E402

TYPES = ("f16", "q8_0", "q4_0")
ASYMMETRIC = tuple(":".join(x) for x in itertools.permutations(TYPES, 2))
CATALOG = ROOT / "docs/catalog.json"
UNSUPPORTED = "model does not support different K ("


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def uniform(profile):
    return {
        (kv, int(n)): sizes for kv, ctx in profile.items() for n, sizes in ctx.items()
    }


def parse(output, errors, ref, profile):
    lines = output.splitlines()
    require(
        len(lines) > 2 and lines[0].startswith("nextn "), "Missing directory metadata"
    )
    keys = ("architecture", "context_limit", "parameters", "layers", "lazy_bytes")
    require(lines[1].split() == [str(ref[k]) for k in keys], "Wrong model metadata")
    base = uniform(profile)
    mixed = {}
    seen = set()
    for row in lines[2:]:
        kv, *values = row.split()
        n, weights, state, compute, repack = map(int, values)
        require(
            weights == ref["model_bytes"] and repack == ref["repacked_bytes"],
            "Different weight allocation",
        )
        require(
            (kv, n) not in seen and state >= 0 and compute > 0,
            "Invalid or duplicate plan",
        )
        seen.add((kv, n))
        if kv in TYPES:
            require(base.pop((kv, n)) == [state, compute], "Original plan changed")
        else:
            require(
                kv in ASYMMETRIC and str(n) in profile["f16"],
                "Unexpected format or context",
            )
            mixed.setdefault(kv, {})[str(n)] = [state, compute]
    require(not base, "Missing original plan")
    expected = len(ASYMMETRIC) * len(profile["f16"])
    if not mixed:
        require(
            errors.count(UNSUPPORTED) == expected, "Unexplained missing mixed plans"
        )
    else:
        require(
            sum(map(len, mixed.values())) == expected, "Partial support needs review"
        )
    return mixed


def execute(binary, build, data, tmp, ref, profile):
    with tempfile.TemporaryDirectory(dir=tmp) as path:
        folder = Path(path)
        first = device.prepare(folder, build, data)
        files = sorted(folder.glob("*.gguf"))
        require(first == files[0] and len(files) == len(build["parts"]), "Wrong parts")
        proc = subprocess.run(
            [
                "prlimit",
                "--as=4294967296",
                "--cpu=90",
                "--core=0",
                "--",
                binary,
                "--inspect-kv",
                *files,
            ],
            stdin=subprocess.DEVNULL,
            env={"PATH": os.defpath, "OMP_NUM_THREADS": "1"},
            capture_output=True,
            timeout=360,
            check=True,
            text=True,
        )
        return parse(proc.stdout, proc.stderr, ref, profile)


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, separators=(",", ":"), sort_keys=True, allow_nan=False)
        f.write("\n")


def run(args):
    builds, data = snapshot()
    catalog = json.loads(CATALOG.read_bytes())
    refs = {
        (s["repo"], s["revision"], b["quant"]): b
        for s in catalog["sources"]
        for b in s["variants"]
    }
    inputs = dict(
        archive=device.SHA256,
        catalog=digest(CATALOG),
        binary=digest(args.binary),
        checker=digest(Path(__file__)),
        runtime=catalog["llama_cpp"],
    )
    plan = args.out / "inputs.json"
    if args.resume:
        require(json.loads(plan.read_bytes()) == inputs, "Changed replay inputs")
    else:
        save(plan, inputs)
    result = args.out / "plans.json"
    require(not result.exists(), "Already finished")
    # Exercise every architecture early. Keep the published catalog order on export.
    ordered = {}
    for i, b in enumerate(builds):
        ordered.setdefault(b["architecture"], i)
    order = list(ordered.values()) + [
        i for i in range(len(builds)) if i not in ordered.values()
    ]
    reports = [None] * len(builds)
    total = unsupported = 0
    for pos, i in enumerate(order, 1):
        b = builds[i]
        tag = identity(b)
        ref = refs[tag]
        profile = catalog["profiles"][ref["profile"]]
        path = args.out / f"{i}.json"
        if path.exists():
            record = json.loads(path.read_bytes())
            require(tuple(record["model"]) == tag, "Changed checkpoint")
        else:
            require(
                shutil.disk_usage(args.out).free > args.reserve_gib * 2**30,
                "Low disk space",
            )
            require(
                shutil.disk_usage(args.tmp).free > 128 * 2**20, "Low temporary space"
            )
            try:
                plans = execute(args.binary, b, data, args.tmp, ref, profile)
            except Exception:
                print("Check", i, *tag, flush=True)
                raise
            record = dict(model=list(tag), plans=plans)
            save(path, record)
        actual = sum(map(len, record["plans"].values()))
        require(actual in (0, 6 * len(profile["f16"])), "Wrong number of plans")
        total += actual
        unsupported += not actual
        reports[i] = record
        if pos in (len(ordered), len(builds)) or pos % 100 == 0:
            print(
                pos,
                "of",
                len(builds),
                "builds,",
                total,
                "mixed plans,",
                unsupported,
                "matched formats only",
                flush=True,
            )
    require(
        inputs["catalog"] == digest(CATALOG)
        and inputs["binary"] == digest(args.binary),
        "Changed inputs",
    )
    save(
        result,
        dict(inputs=inputs, records=reports, count=total, unsupported=unsupported),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=WORK / "mixed-plans")
    parser.add_argument("--binary", type=Path, default=WORK / "planner")
    parser.add_argument("--tmp", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--reserve-gib", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    require(args.reserve_gib >= 1, "Invalid reserve")
    if not args.resume:
        args.out.mkdir()
    with (args.out / "run.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
