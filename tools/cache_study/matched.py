"""Score matched passage endings at 2K and 16K on Glimmer and compact Qwen4."""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import math
import os
import re
import resource
from pathlib import Path

if __package__:
    from . import large
else:
    import large

require = large.require
digest = large.digest
PAIRS = large.kv_check.SWAP
SIZES = (2048, 16384)
MODELS = ("qwen4", "glimmer")
SPAN, PASSAGES, TAIL = 16384, 4, 1024
COUNT = PASSAGES * (TAIL - 1)
TESTS = [(m, n, k, v) for n in SIZES for m in MODELS for k, v in PAIRS]


def setup():
    return {
        "schema": 1,
        "runner_sha256": digest(Path(__file__)),
        "measurement_sha256": digest(Path(large.__file__)),
        "checker_sha256": digest(Path(large.kv_check.__file__)),
        "manifest_sha256": digest(large.MANIFEST),
        "scorer_sha256": digest(Path(__file__).with_name("kv_suffix.cpp")),
        "tests": [list(case) for case in TESTS],
        "span": SPAN,
        "passages": PASSAGES,
        "tail": TAIL,
        "threads": large.THREADS,
        "no_repack": True,
    }


def parse_predictions(path, width):
    """Match positions independently of how the scorer divided the input."""
    with path.open(newline="") as stream:
        rows = csv.reader(stream, delimiter="\t")
        require(
            next(rows, None) == ["passage", "position", "target", "predicted", "nll"],
            "Unexpected score columns",
        )
        readings = []
        for passage in range(1, PASSAGES + 1):
            for target_pos in range(passage * SPAN - TAIL + 1, passage * SPAN):
                row = next(rows, None)
                require(row is not None and len(row) == 5, "Missing prediction")
                p, pos, target, predicted = map(int, row[:4])
                loss = float(row[-1])
                require((p, pos) == (passage, target_pos), "Unexpected target position")
                require(
                    0 <= target < width and 0 <= predicted < width,
                    "Token outside vocabulary",
                )
                require(math.isfinite(loss) and loss >= 0, "Invalid loss")
                readings.append((target, predicted, loss))
        require(next(rows, None) is None, "Extra prediction")
        return readings


def ppl(rows):
    return math.exp(math.fsum(row[2] for row in rows) / len(rows))


def validate_log(text, n, k, v):
    """Check actual allocations and formats in the b13638 log."""
    for key, expected in [
        ("n_ctx", n),
        ("n_seq_max", 1),
        ("n_batch", 512),
        ("n_ubatch", 128),
        ("flash_attn", "enabled"),
    ]:
        values = re.findall(rf"llama_context: {key}\s*=\s*(\S+)", text)
        require(values == [str(expected)], "Unexpected runtime setting " + key)
    require(
        "CPU_REPACK model buffer" not in text and "LLAMA_ATTN_ROT_DISABLE" not in text,
        "Wrong runtime mode",
    )
    tables = re.findall(
        r"llama_kv_cache: size =\s*([\d.]+) MiB [^\n]+?K \((\w+)\):\s*([\d.]+) MiB, V \((\w+)\):\s*([\d.]+) MiB",
        text,
    )
    require(
        tables and len(tables) == text.count("llama_kv_cache: size ="),
        "Incomplete KV log",
    )
    for total, left, a, right, b in tables:
        require(
            (left, right) == (k, v)
            and abs(float(total) - float(a) - float(b)) < 0.015001,
            "Wrong cache layout",
        )
    buffers = {}
    for name in ("KV", "rotation", "RS"):
        buffers[name] = list(
            map(
                float, re.findall(rf"CPU\s+{name} buffer size\s*=\s*([\d.]+) MiB", text)
            )
        )
    require(
        buffers["KV"]
        and abs(math.fsum(buffers["KV"]) - math.fsum(float(t[0]) for t in tables))
        < 0.011,
        "Unexpected KV total",
    )
    (width,) = re.findall(r"print_info: n_vocab\s*=\s*(\d+)", text)
    return int(width), buffers


def checkpoint(args, i, case, env, locks):
    name, n, k, v = case
    stem = args.out / f"{i:02d}-{name}-{n}-{k}-{v}"
    log = stem.with_suffix(".log")
    raw = stem.with_suffix(".tsv")
    exit_file = stem.with_suffix(".exit")
    record = stem.with_suffix(".json")
    if not log.exists():
        require(
            not args.check
            and not any(
                p.exists() or p.is_symlink() for p in (log, raw, exit_file, record)
            ),
            "Review incomplete setting before continuing",
        )
        cmd = [
            args.binary,
            getattr(args, name),
            args.text,
            k,
            v,
            *map(str, (n, SPAN, PASSAGES, large.THREADS, TAIL, 0)),
            raw,
        ]
        receipt = large.measure(args, cmd, env, log, locks)
        if raw.is_file():
            receipt["records_sha256"] = digest(raw)
        large.write(exit_file, receipt)
    require(exit_file.is_file(), "Review incomplete log " + log.name)
    receipt = json.loads(exit_file.read_bytes())
    require(receipt["log_sha256"] == digest(log), "Log changed")
    result = dict(model=name, context_tokens=n, key_type=k, value_type=v, **receipt)
    if receipt["exit"] or receipt["stop"]:
        result["status"] = receipt["stop"] or "evaluator_error"
        rows = []
    else:
        require(receipt["records_sha256"] == digest(raw), "Predictions changed")
        text = log.read_text(errors="replace")
        width, buffers = validate_log(text, n, k, v)
        rows = parse_predictions(raw, width)
        trace = re.findall(
            r"passage=(\d+) predictions=(\d+) cumulative_ppl=([\d.]+)", text
        )
        require(len(trace) == PASSAGES, "Missing passage summaries")
        for passage, (p, seen, reading) in enumerate(trace, 1):
            count = passage * (TAIL - 1)
            require(
                (int(p), int(seen)) == (passage, count)
                and abs(float(reading) - ppl(rows[:count])) < 5.1e-9,
                "Cumulative perplexity differs",
            )
        result.update(
            status="ok",
            buffers_mib=buffers,
            vocab=width,
            predictions=len(rows),
            ppl=ppl(rows),
        )
    require(not args.check or record.exists(), "Missing saved result")
    large.confirm(record, result)
    return result, rows


def compare(rows, reference):
    require(len(rows) == len(reference) > 0, "Incomplete matched comparison")
    require(
        all(a[0] == b[0] for a, b in zip(rows, reference, strict=True)),
        "Target tokens differ",
    )
    return {
        "predictions": len(rows),
        "ppl": ppl(rows),
        "ratio_to_f16": ppl(rows) / ppl(reference),
        "correct": sum(y == best for y, best, _ in rows),
        "changed": sum(a[1] != b[1] for a, b in zip(rows, reference, strict=True)),
        "gained": sum(
            a[0] == a[1] and b[0] != b[1] for a, b in zip(rows, reference, strict=True)
        ),
        "lost": sum(
            a[0] != a[1] and b[0] == b[1] for a, b in zip(rows, reference, strict=True)
        ),
    }


def summarize(readings):
    """Use matched token IDs in all six runs for each model, including both lengths."""
    settings = []
    ratios = []
    for name in MODELS:
        base = readings[name, SIZES[0], "f16", "f16"]
        for n in SIZES:
            reference = readings[name, n, "f16", "f16"]
            compare(reference, base)
            for k, v in PAIRS:
                rows = readings[name, n, k, v]
                metrics = compare(rows, reference)
                require(metrics["predictions"] == COUNT, "Wrong number of predictions")
                per_passage = [
                    compare(rows[i : i + TAIL - 1], reference[i : i + TAIL - 1])
                    for i in range(0, COUNT, TAIL - 1)
                ]
                settings.append(
                    dict(
                        model=name,
                        context_tokens=n,
                        key_type=k,
                        value_type=v,
                        **metrics,
                        passages=per_passage,
                    )
                )

        def ratio(model, n, slice_):
            return ppl(readings[model, n, "q8_0", "q4_0"][slice_]) / ppl(
                readings[model, n, "q4_0", "q8_0"][slice_]
            )

        for i in range(PASSAGES + 1):
            span = slice((i - 1) * (TAIL - 1), i * (TAIL - 1)) if i else slice(None)
            short, long = (ratio(name, n, span) for n in SIZES)
            ratios.append(
                {
                    "model": name,
                    "passage": i or None,
                    "short": short,
                    "long": long,
                    "ratio": long / short,
                }
            )
    return {"settings": settings, "swaps": ratios}


def run(args, locks=()):
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if not args.check and not args.resume:
        args.out.mkdir(mode=0o700)
    require(
        args.out.is_dir()
        and not args.out.is_symlink()
        and args.out.stat().st_mode & 0o077 == 0,
        "Use a private working directory",
    )
    protocol = args.out / "protocol.json"
    final = args.out / "report.json"
    with (args.out / "run.lock").open("rb" if args.check else "ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(
            protocol.exists() == (args.check or args.resume), "Unexpected protocol file"
        )
        require(final.exists() == args.check, "Use --check only for a completed run")
        spec = setup()
        if args.check:
            env = {}
            spec["binary_sha256"] = json.loads(protocol.read_bytes())["binary_sha256"]
        else:
            require(large.space_problem(args) is None, "Insufficient resources")
            files, _ = large.verify_files(args)
            files.append(args.binary)
            stamps = large.kv_check.stamp(files)
            spec["binary_sha256"] = digest(args.binary)
            env = large.environment(args.runtime)
        large.confirm(protocol, spec)
        readings = {}
        results = []
        for i, case in enumerate(TESTS, 1):
            if not args.check:
                require(stamps == large.kv_check.stamp(files), "Input changed")
            row, tokens = checkpoint(args, i, case, env, (*locks, lock.fileno()))
            if not args.check:
                require(stamps == large.kv_check.stamp(files), "Input changed")
                print(i, *case, row["status"], row.get("ppl"), flush=True)
            results.append(row)
            if row["status"] != "ok":
                break
            readings[case] = tokens
        report = dict(
            **spec, results=results, omitted=[list(c) for c in TESTS[len(results) :]]
        )
        if len(readings) == len(TESTS):
            report.update(summarize(readings))
        large.confirm(final, report)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    paths = ("glimmer", "qwen4", "text", "runtime", "binary")
    for name in paths:
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--out", type=Path, required=True)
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
        for name in paths:
            if not getattr(args, name):
                parser.error("--" + name + " required")
            setattr(args, name, getattr(args, name).absolute())
    report = run(args)
    if "swaps" not in report:
        raise SystemExit("Incomplete run. Check records before continuing.")
    print(
        "Verified",
        len(report["settings"]),
        "settings and",
        sum(x["predictions"] for x in report["results"]),
        "predictions",
    )


if __name__ == "__main__":
    main()
