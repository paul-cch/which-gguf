"""Add Q8/Q8 and Q4/Q4 to a checked, matched-window KV study without repeating F16."""

from __future__ import annotations

import argparse
import fcntl
import os
import resource
from pathlib import Path
from types import SimpleNamespace

if __package__:
    from . import matched as m
else:
    import matched as m

require = m.require
TYPES = ("q8_0", "q4_0")


def compare(model, readings):
    """Compare with the same model, target IDs and window length in F16."""
    settings = []
    ratios = []
    keys = {(n, fmt) for n in m.SIZES for fmt in ("f16", *TYPES)}
    require(set(readings) == keys, "Incomplete grid")
    width = m.TAIL - 1
    short, long = m.SIZES
    for n in m.SIZES:
        baseline = readings[n, "f16"]
        require(len(baseline) == m.COUNT, "Wrong prediction count")
        m.compare(baseline, readings[short, "f16"])
        for fmt in TYPES:
            rows = readings[n, fmt]
            totals = m.compare(rows, baseline)
            pieces = [
                m.compare(rows[i : i + width], baseline[i : i + width])
                for i in range(0, m.COUNT, width)
            ]
            settings.append(
                dict(
                    model=model,
                    context_tokens=n,
                    key_type=fmt,
                    value_type=fmt,
                    **totals,
                    passages=pieces,
                )
            )
    for i in range(m.PASSAGES + 1):
        block = slice((i - 1) * width, i * width) if i else slice(None)
        vs_f16 = {}
        for n in m.SIZES:
            base = m.ppl(readings[n, "f16"][block])
            vs_f16[n] = [m.ppl(readings[n, f][block]) / base for f in TYPES]
        for j, fmt in enumerate(TYPES):
            before, after = vs_f16[short][j], vs_f16[long][j]
            ratios.append(
                dict(
                    model=model,
                    passage=i or None,
                    cache=fmt,
                    short=before,
                    long=after,
                    ratio=after / before,
                )
            )
    return {"settings": settings, "comparisons": ratios}


def reference(folder, model):
    """Recompute all earlier summaries from the private files before reuse."""
    args = SimpleNamespace(out=folder, check=True, resume=False)
    report = m.run(args)
    require(not report["omitted"] and "swaps" in report, "Incomplete reference")
    traces = {}
    for i, case in enumerate(m.TESTS, 1):
        name, n, k, v = case
        if name == model and k == v == "f16":
            record, rows = m.checkpoint(args, i, case, None, ())
            require(record == report["results"][i - 1], "Different F16 reference")
            traces[n, k] = rows
    return report["binary_sha256"], traces


def run(args, locks=()):
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    model = args.model
    require(model in m.MODELS, "Unsupported model")
    base, out = args.reference, args.out
    require(
        not out.resolve().is_relative_to(base.resolve())
        and not base.resolve().is_relative_to(out.resolve()),
        "Keep both results in separate folders",
    )
    test_cases = [(model, n, f, f) for n in m.SIZES for f in TYPES]
    report = base / "report.json"
    initial = m.digest(report)
    binary, traces = reference(base, model)
    require(m.digest(report) == initial, "Reference changed")
    if not args.check and not args.resume:
        out.mkdir(mode=0o700)
    require(
        out.is_dir() and not out.is_symlink() and out.stat().st_mode & 0o077 == 0,
        "Use a private working directory",
    )
    with (out / "run.lock").open("rb" if args.check else "ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol, final = out / "protocol.json", out / "report.json"
        require(
            protocol.exists() == (args.check or args.resume),
            "Check previous run status",
        )
        require(final.exists() == args.check, "Check completed reports with --check")
        spec = dict(
            schema=1,
            runner_sha256=m.digest(Path(__file__)),
            reference_sha256=initial,
            reference_runner_sha256=m.digest(Path(m.__file__)),
            binary_sha256=binary,
            tests=[list(case) for case in test_cases],
        )
        env = None
        if not args.check:
            require(m.large.space_problem(args) is None, "Insufficient resources")
            files, _ = m.large.verify_files(args)
            files.extend([args.binary, report])
            stamps = m.large.kv_check.stamp(files)
            require(m.digest(args.binary) == binary, "Different scoring binary")
            env = m.large.environment(args.runtime)
        m.large.confirm(protocol, spec)
        records = []
        for i, case in enumerate(test_cases, 1):
            if not args.check:
                require(stamps == m.large.kv_check.stamp(files), "Input changed")
            row, values = m.checkpoint(args, i, case, env, (*locks, lock.fileno()))
            if not args.check:
                require(stamps == m.large.kv_check.stamp(files), "Input changed")
                print(i, *case, row["status"], flush=True)
            records.append(row)
            if row["status"] != "ok":
                break
            traces[case[1], case[2]] = values
        aggregate = dict(
            **spec,
            results=records,
            omitted=[list(c) for c in test_cases[len(records) :]],
        )
        if all(r["status"] == "ok" for r in records) and not aggregate["omitted"]:
            aggregate.update(compare(model, traces))
        require(m.digest(report) == initial, "Reference changed")
        m.large.confirm(final, aggregate)
        return aggregate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=m.MODELS, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    paths = ("glimmer", "qwen4", "text", "runtime", "binary")
    for name in paths:
        parser.add_argument("--" + name, type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true")
    modes.add_argument("--resume", action="store_true")
    parser.add_argument("--min-free-gib", type=int, default=5)
    parser.add_argument("--min-ram-mib", type=int, default=1500)
    parser.add_argument("--stop-at", type=int, default=0, help="Unix timestamp")
    args = parser.parse_args()
    if min(args.min_free_gib, args.min_ram_mib, args.stop_at) < 0:
        parser.error("Use nonnegative resource limits")
    if not args.check:
        for name in paths:
            if not getattr(args, name):
                parser.error("--" + name + " is required")
            setattr(args, name, getattr(args, name).absolute())
    result = run(args)
    if "comparisons" not in result:
        raise SystemExit("Incomplete run. Inspect records before continuing.")
    print("Verified", len(result["settings"]), "additional KV settings")


if __name__ == "__main__":
    main()
