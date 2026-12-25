"""Does the choice of cache change the same answers when we score one sentence at a time?"""

from __future__ import annotations

import argparse
import fcntl
import os
import resource
from pathlib import Path

if __package__:
    from . import wino
else:
    import wino
large, require = wino.large, wino.require
F16, Q8, Q4 = wino.FORMATS
# Keep the six cache orders and the same group boundaries.
TESTS = [(i, fmt, 1) for i, order in enumerate(wino.ORDER) for fmt in order] + [
    (0, F16, 8)
]
PAIRS = ((Q4, F16), (Q8, F16), (Q4, Q8))


def paired(candidate, reference, labels):
    scores = wino.compare(candidate, reference, labels)
    scores["reference_correct"] = (
        scores["correct"] - len(scores["gained"]) + len(scores["lost"])
    )
    return scores


def intersection(batched, serial):
    """Distinguish changes with the same direction from reversals."""
    g, l = (set(batched[k]) for k in ("gained", "lost"))
    a, b = (set(serial[k]) for k in ("gained", "lost"))
    return {
        "both_gained": sorted(g & a),
        "both_lost": sorted(l & b),
        "opposite": sorted((g & b) | (l & a)),
        "batched_only": sorted((g | l) - (a | b)),
        "serial_only": sorted((a | b) - (g | l)),
    }


def summarize(original, serial, repeat, labels):
    full = set(range(wino.ITEMS))
    require(len(labels) == len(full) and set(labels) == {1, 2}, "Missing labels")
    for x in (original, serial):
        require(all(set(x[f]) == full for f in wino.FORMATS), "Incomplete answers")
    require(
        set(original["serial"]) == set(wino.indices(6))
        and set(repeat) == set(wino.indices(0)),
        "Missing repetition",
    )

    def group(ids):
        def subset(x):
            return {k: {i: x[k][i] for i in ids} for k in wino.FORMATS}

        old, new = subset(original), subset(serial)
        by_cache = [
            dict(cache=f, **paired(new[f], old[f], labels)) for f in wino.FORMATS
        ]
        contrasts = []
        for f, r in PAIRS:
            batched = paired(old[f], old[r], labels)
            single = paired(new[f], new[r], labels)
            contrasts.append(
                {
                    "cache": f,
                    "reference": r,
                    "batched": batched,
                    "serial": single,
                    "overlap": intersection(batched, single),
                }
            )
        return {"across_layouts": by_cache, "within_layouts": contrasts}

    def replica(actual, reference):
        ref = {k: reference[k] for k in actual}
        return dict(
            **paired(actual, ref, labels),
            identical_margins=sum(actual[k][3] == ref[k][3] for k in ref),
            max_abs_margin_change=max(abs(actual[k][3] - ref[k][3]) for k in ref),
        )

    return {
        "overall": group(range(wino.ITEMS)),
        "groups": [group(wino.indices(i)) for i in range(len(wino.ORDER))],
        "repeat_batched": replica(repeat, original[F16]),
        "repeat_serial": replica(
            {k: serial[F16][k] for k in original["serial"]}, original["serial"]
        ),
    }


def previous(args, lines, labels):
    # All old checkpoints are read-only and independently checked against the protocol.
    check = argparse.Namespace(**vars(args))
    check.out = args.baseline
    check.check = True
    check.resume = False
    report = wino.run(check)
    require(not report["omitted"] and "overall" in report, "Finish wino.py first")
    rows = {k: {} for k in (*wino.FORMATS, "serial")}
    for n, case in enumerate(wino.TESTS, 1):
        _block, fmt, lanes = case
        entry, values = wino.checkpoint(check, n, case, lines, None, ())
        require(entry == report["results"][n - 1], "Unexpected baseline result")
        rows[fmt if lanes > 1 else "serial"].update(values)
    require(
        all(report[k] == v for k, v in wino.summarize(rows, labels).items()),
        "Changed baseline choices",
    )
    return report, rows


def run(args, locks=()):
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    require(args.baseline.resolve() != args.out.resolve(), "Use a separate directory")
    lines, labels = wino.prepare(args.csv.read_bytes())
    baseline, old = previous(args, lines, labels)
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
        env = None
        if not args.check:
            require(large.space_problem(args) is None, "Insufficient resources")
            paths, stamps = wino.files(args)
            require(
                large.digest(args.binary) == baseline["binary_sha256"],
                "Use the same scorer",
            )
            env = large.environment(args.runtime)
        identity = {
            "schema": 1,
            "runner_sha256": large.digest(Path(__file__)),
            "baseline_sha256": large.digest(args.baseline / "report.json"),
            "binary_sha256": baseline["binary_sha256"],
            "tests": [list(t) for t in TESTS],
        }
        large.confirm(spec, identity)
        records, values, repeat = [], {k: {} for k in wino.FORMATS}, {}
        for n, case in enumerate(TESTS, 1):
            if not args.check:
                require(stamps == large.kv_check.stamp(paths), "Input changed")
            row, results = wino.checkpoint(
                args, n, case, lines, env, (*locks, lock.fileno())
            )
            if not args.check:
                require(stamps == large.kv_check.stamp(paths), "Input changed")
                print(n, *case, row["status"], flush=True)
            records.append(row)
            if row["status"] != "ok":
                break
            if case[2] == 1:
                require(
                    row["batches"] == 2 * row["items"], "Expected one option per batch"
                )
                dest = values[case[1]]
            else:
                dest = repeat
            require(not dest.keys() & results.keys(), "Repeated answer")
            dest.update(results)
        report = dict(
            **identity,
            results=records,
            omitted=[list(c) for c in TESTS[len(records) :]],
        )
        require(
            large.digest(args.baseline / "report.json") == identity["baseline_sha256"],
            "Baseline changed",
        )
        if not report["omitted"] and all(r["status"] == "ok" for r in records):
            report.update(summarize(old, values, repeat, labels))
        large.confirm(final, report)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for f in ("out", "baseline", "csv"):
        parser.add_argument("--" + f, required=True, type=Path)
    for f in ("binary", "model", "runtime"):
        parser.add_argument("--" + f, type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true")
    modes.add_argument("--resume", action="store_true")
    parser.add_argument("--min-free-gib", type=int, default=5)
    parser.add_argument("--min-ram-mib", type=int, default=1500)
    parser.add_argument(
        "--stop-at", type=int, default=0, help="Unix timestamp for a hard stop"
    )
    args = parser.parse_args()
    if min(args.min_free_gib, args.min_ram_mib, args.stop_at) < 0:
        parser.error("Use nonnegative resource limits")
    if not args.check:
        if not (args.binary and args.model and args.runtime):
            parser.error("Supply --binary, --model and --runtime for new measurements")
        args.binary = args.binary.absolute()
    out = run(args)
    if "overall" not in out:
        raise SystemExit("Incomplete run. Inspect records before continuing.")
    for row in out["overall"]["within_layouts"]:
        print(
            row["cache"],
            "vs",
            row["reference"],
            "changed choices",
            row["batched"]["changed"],
            "batched,",
            row["serial"]["changed"],
            "serial",
        )


if __name__ == "__main__":
    main()
