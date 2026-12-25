"""Swap the Qwen4 PLE only. Measure CPU memory and forced choices on Linux."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import resource
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from cache_study import wino

large, require, digest = wino.large, wino.require, wino.digest
manifest = HERE / "ple-files.json"
files = json.loads(manifest.read_bytes())
NAMES = ("IQ4_NL", "PTQ1_0", "Q2_0-opt", "Q1_0")
CASES = ((6, 1, "auto"), *((block, 8, "auto") for block in range(6)))
EXTRA = ((0, 8, "on"), (6, 1, "on"))
PARAMETERS = 56376690560


def expected(table):
    return (*CASES, *EXTRA) if table == "Q1_0" else CASES


def measure_log(log, table, mode):
    """Match the selected tensor by file inode and byte count in the scorer."""
    meta = files["tables"][table]
    size = meta["bytes"]
    payload = size - meta["header_bytes"]
    lazy = payload if mode == "on" or payload > 2**32 else 0
    details = re.findall(
        r"^ple mode=(\w+) lazy_bytes=(\d+) parameters=(\d+)$", log, re.MULTILINE
    )
    require(
        details == [(mode, str(lazy), str(PARAMETERS))],
        "Unexpected table or loading mode",
    )
    phases = re.findall(
        r"^ple phase=(\w+) mapped_kib=(\d+) rss_kib=(\d+)$", log, re.MULTILINE
    )
    require(
        [p for p, _, _ in phases] == ["loaded", "scored"], "Missing memory observations"
    )
    rss = {}
    for phase, mapped, resident in phases:
        require(
            size - 4096 <= int(mapped) * 1024 < size + 65536, "Unexpected table mapping"
        )
        require(0 <= int(resident) <= int(mapped), "Bad resident size")
        rss[phase] = int(resident)
    require(rss["scored"] > 0, "No table pages resident at the end of scoring")
    return {"lazy_bytes": lazy, "table_rss_kib": rss}


def identity(table, binary_sha):
    return {
        "schema": 1,
        "table": table,
        "first_sha256": files["first"]["sha256"],
        "table_sha256": files["tables"][table]["sha256"],
        "csv_sha256": wino.SOURCE,
        "bundle_sha256": {
            name.name: digest(name)
            for name in (
                manifest,
                HERE / "ple-score.patch",
                Path(__file__),
                Path(wino.__file__),
                Path(large.__file__),
                Path(large.kv_check.__file__),
                large.MANIFEST,
                HERE.parent / "cache_study/wino_score.cpp",
            )
        },
        "binary_sha256": binary_sha,
        "cache": "f16",
        "threads": large.THREADS,
        "cases": [list(case) for case in expected(table)],
    }


def verify_inputs(args):
    verify = [(args.first, files["first"]), (args.ple, files["tables"][args.table])]
    paths = [
        args.first,
        args.ple,
        args.binary,
        args.csv,
        *(args.runtime / name for name in large.SPEC["runtime"]),
    ]
    stamp = large.kv_check.stamp(paths)
    require(
        args.first.name.endswith("-00001-of-00002.gguf"),
        "Keep the first shard's numbered filename",
    )
    for p, ref in verify:
        require(
            p.is_file()
            and p.stat().st_size == ref["bytes"]
            and digest(p) == ref["sha256"],
            "Unexpected input file, check ple-files.json",
        )
    require(digest(args.csv) == wino.SOURCE, "Use the pinned CSV")
    for name, value in large.SPEC["runtime"].items():
        require(digest(args.runtime / name) == value, "Use the official b13638 runtime")
    require(stamp == large.kv_check.stamp(paths), "Inputs changed during verification")
    return paths, stamp


def checkpoint(args, case, lines, env, locks):
    block, lanes, mode = case
    root = args.out / f"{block}-{lanes}-{mode}"
    text, log, score, receipt, record = (
        root.with_suffix(ext) for ext in (".txt", ".log", ".tsv", ".exit", ".json")
    )
    raw = wino.formatted(lines, block)
    if not log.exists():
        require(
            not args.check
            and not any(
                p.exists() or p.is_symlink()
                for p in (text, log, score, receipt, record)
            ),
            "Review incomplete run first",
        )
        with text.open("xb") as file:
            file.write(raw)
        cmd = [
            args.binary,
            args.first,
            text,
            "f16",
            str(large.THREADS),
            str(lanes),
            score,
            args.ple,
            mode,
        ]
        status = large.measure(args, cmd, env, log, locks)
        if score.is_file():
            status["scores_sha256"] = digest(score)
        large.write(receipt, status)
    require(
        receipt.is_file() and text.read_bytes() == raw, "Interrupted or changed input"
    )
    status = json.loads(receipt.read_bytes())
    require(
        status["exit"] == 0 and not status["stop"],
        "Scorer failed or reached a resource limit",
    )
    require(
        status["log_sha256"] == digest(log)
        and status["scores_sha256"] == digest(score),
        "Outputs changed",
    )
    contents = log.read_text(errors="replace")
    measurements = measure_log(contents, args.table, mode)
    counts = wino.check_log(contents, "f16", lanes, wino.PLAN[block])
    rows = wino.parse_scores(score, wino.indices(block), counts)
    result = {
        "block": block,
        "sequences": lanes,
        "mode": mode,
        **counts,
        **status,
        **measurements,
    }
    require(not args.check or record.is_file(), "Missing saved result")
    large.confirm(record, result)
    return result, rows


def subset(rows, ids):
    return {i: rows[i] for i in ids}


def compare(current, ref, labels):
    summary = wino.compare(current, ref, labels)
    summary["max_abs_margin_change"] = max(
        abs(row[3] - ref[i][3]) for i, row in current.items()
    )
    return summary


def summarize(rows, labels):
    combined = {}
    for block in range(6):
        part = rows[block, 8, "auto"]
        require(set(part) == set(wino.indices(block)), "Wrong item order")
        combined.update(part)
    require(set(combined) == set(range(wino.ITEMS)), "Missing question")
    serial = rows[6, 1, "auto"]
    result = {
        "overall": wino.compare(combined, combined, labels),
        "serial": compare(serial, subset(combined, wino.indices(6)), labels),
    }
    for block, lanes, mode in EXTRA:
        case = (block, lanes, mode)
        if case in rows:
            result[f"force_on_{block}"] = compare(
                rows[case], rows[block, lanes, "auto"], labels
            )
    return result, combined


def run(args, locks=()):
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    lines, labels = wino.prepare(args.csv.read_bytes())
    if not args.check and not args.resume:
        args.out.mkdir(mode=0o700)
    require(
        args.out.is_dir()
        and not args.out.is_symlink()
        and args.out.stat().st_mode & 0o077 == 0,
        "Use a private working directory",
    )
    with (args.out / "run.lock").open("rb" if args.check else "ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec, final = args.out / "protocol.json", args.out / "report.json"
        require(
            spec.exists() == (args.check or args.resume)
            and final.exists() == args.check,
            "Review existing results",
        )
        if args.check:
            env = None
            protocol = identity(
                args.table, json.loads(spec.read_bytes())["binary_sha256"]
            )
        else:
            require(large.space_problem(args) is None, "Insufficient resources")
            paths, stamp = verify_inputs(args)
            env = large.environment(args.runtime)
            protocol = identity(args.table, digest(args.binary))
        large.confirm(spec, protocol)
        results, data = [], {}
        for case in expected(args.table):
            if not args.check:
                require(stamp == large.kv_check.stamp(paths), "Input changed")
            row, values = checkpoint(args, case, lines, env, (*locks, lock.fileno()))
            if not args.check:
                require(stamp == large.kv_check.stamp(paths), "Input changed")
            results.append(row)
            data[case] = values
            print(
                args.table,
                case,
                row["items"],
                "items",
                row["peak_kib"],
                "KiB peak",
                flush=True,
            )
        summary, paired = summarize(data, labels)
        report = {**protocol, "results": results, **summary}
        large.confirm(final, report)
        return report, paired


def combine(runs, labels):
    require(set(runs) == set(NAMES), "Need all four tables")
    reference = runs["IQ4_NL"][0]
    pairs = []
    for i, name in enumerate(NAMES):
        doc, selected = runs[name]
        require(
            doc["table"] == name
            and doc["binary_sha256"] == reference["binary_sha256"]
            and doc["bundle_sha256"] == reference["bundle_sha256"],
            "Different inputs or scorer",
        )
        require(len(selected) == wino.ITEMS, "Incomplete table")
        for prior in NAMES[:i]:
            base = runs[prior][1]
            pairs.append(
                {
                    "table": name,
                    "reference": prior,
                    **wino.compare(selected, base, labels),
                }
            )
    return {
        "schema": 1,
        "comparisons": pairs,
        "reports": {name: runs[name][0] for name in NAMES},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Parent for private per-table directories",
    )
    parser.add_argument("--table", choices=NAMES)
    parser.add_argument("--first", type=Path)
    parser.add_argument("--ple", type=Path)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--runtime", type=Path)
    parser.add_argument("--min-free-gib", type=int, default=2)
    parser.add_argument("--min-ram-mib", type=int, default=1500)
    parser.add_argument("--stop-at", type=int, help="Optional Unix timestamp")
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument(
        "--check",
        action="store_true",
        help="Validate one table without loading weights",
    )
    flags.add_argument(
        "--resume", action="store_true", help="Continue from completed checkpoints only"
    )
    flags.add_argument(
        "--combine", action="store_true", help="Validate and compare four saved runs"
    )
    args = parser.parse_args()
    base = args.out
    os.umask(0o077)
    if args.min_free_gib < 1 or args.min_ram_mib < 1:
        parser.error("Use positive limits")
    if args.combine:
        if args.table:
            parser.error("--combine reads every table")
        _, labels = wino.prepare(args.csv.read_bytes())
        runs = {}
        args.check = True
        for name in NAMES:
            args.table = name
            args.out = base / name
            runs[name] = run(args)
        result = combine(runs, labels)
        large.confirm(base / "comparisons.json", result)
        for row in result["comparisons"]:
            print(
                row["table"],
                "vs",
                row["reference"],
                row["correct"],
                "correct",
                row["changed"],
                "changed",
            )
    else:
        if not args.table:
            parser.error("Use --table or --combine")
        if not args.check:
            if not all([args.first, args.ple, args.binary, args.runtime]):
                parser.error("Supply --first, --ple, --binary and --runtime")
            args.binary = args.binary.absolute()
            args.runtime = args.runtime.absolute()
            base.mkdir(exist_ok=True, mode=0o700)
        args.out = base / args.table
        doc, _ = run(args)
        print(doc["overall"]["correct"], "correct of", wino.ITEMS)


if __name__ == "__main__":
    main()
