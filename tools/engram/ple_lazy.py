"""Complete the five other Q1_0 partitions with --lazy-mode on after the first experiment."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import resource
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ple_quality as study

ORIGINAL = "6ec9355c4510fb768c0a075336947c47449aa7fdaf46ca6a896bc5e65657b725"


def verify(report, extra):
    base = report["reports"]["Q1_0"]
    cases = base["results"]
    default = [x for x in cases if x["mode"] == "auto" and x["sequences"] == 8]
    first = [x for x in cases if x["mode"] == "on" and x["sequences"] == 8]
    forced = first + extra
    for rows in (default, forced):
        study.require(
            [x["block"] for x in rows] == list(range(6))
            and all(x["sequences"] == 8 for x in rows)
            and [sum(x[k] for x in rows) for k in ("items", "decoded", "scored")]
            == [1267, 53111, 14200],
            "Expected six complete partitions",
        )
    size = study.files["tables"]["Q1_0"]["bytes"] - 192
    for a, b in zip(default, forced, strict=True):
        study.require(
            a["mode"] == "auto"
            and a["lazy_bytes"] == 0
            and b["mode"] == "on"
            and b["lazy_bytes"] == size
            and a["exit"] == b["exit"] == 0
            and not a["stop"]
            and not b["stop"],
            "Different table, mode or status",
        )
        study.require(
            all(
                a[k] == b[k]
                for k in (
                    "block",
                    "items",
                    "decoded",
                    "scored",
                    "longest",
                    "batches",
                    "sequences",
                )
            ),
            "Scoring changed",
        )
    return [
        a["scores_sha256"] == b["scores_sha256"]
        for a, b in zip(default, forced, strict=True)
    ]


def run(args, locks=()):
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    args.table = "Q1_0"
    require = study.require
    doc = json.loads(args.report.read_bytes())
    original = doc["reports"][args.table]
    reference = study.digest(args.report)
    require(
        reference == ORIGINAL or args.local,
        "Pass --local to compare with your own previous four-table report",
    )
    protocol = study.identity(args.table, original["binary_sha256"])
    require(
        all(original[k] == v for k, v in protocol.items()), "Input or scorer mismatch"
    )
    lines, labels = study.wino.prepare(args.csv.read_bytes())
    if not args.check:
        args.out.mkdir(mode=0o700)
    require(
        args.out.is_dir()
        and not args.out.is_symlink()
        and args.out.stat().st_mode & 0o077 == 0,
        "Use a private working directory",
    )
    with (args.out / "run.lock").open("rb" if args.check else "xb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        env = None
        if not args.check:
            require(
                study.digest(args.binary) == original["binary_sha256"],
                "Different binary",
            )
            paths, stamp = study.verify_inputs(args)
            env = study.large.environment(args.runtime)
        results = []
        for block in range(1, 6):
            if not args.check:
                require(study.large.kv_check.stamp(paths) == stamp, "Input changed")
            summary, choices = study.checkpoint(
                args, (block, 8, "on"), lines, env, (*locks, lock.fileno())
            )
            results.append(summary)
            part = study.wino.compare(choices, choices, labels)
            print(
                block, part["items"], part["correct"], summary["peak_kib"], flush=True
            )
        if not args.check:
            require(study.large.kv_check.stamp(paths) == stamp, "Input changed")
        result = {
            "schema": 1,
            "original_sha256": reference,
            "binary_sha256": original["binary_sha256"],
            "extra": results,
            "same_scores": verify(doc, results),
        }
        out = args.out / "report.json"
        require(args.check == out.is_file(), "Unclear result path")
        study.large.confirm(out, result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("csv", "out", "report", "binary", "runtime", "first", "ple"):
        parser.add_argument(
            "--" + key, type=Path, required=key in ("csv", "out", "report")
        )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Read the saved results without the weights",
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help="Use your own compatible first experiment as the baseline",
    )
    parser.add_argument("--min-free-gib", type=int, default=2)
    parser.add_argument("--min-ram-mib", type=int, default=1024)
    parser.add_argument("--stop-at", type=int)
    args = parser.parse_args()
    if not args.check and not all((args.first, args.ple, args.runtime, args.binary)):
        parser.error(
            "To score the remaining partitions, supply --binary, --runtime, --first and --ple"
        )
    os.umask(0o077)
    with contextlib.redirect_stdout(sys.stderr):
        result = run(args)
    print(
        sum(result["same_scores"]),
        "of six full score files identical to automatic loading",
    )


if __name__ == "__main__":
    main()
