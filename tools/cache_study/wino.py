"""Compare Qwen4 cache formats on WinoGrande validation without network access."""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import io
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
SOURCE = "6726173ef65ffdc4abb0d28b755375d288ffb3eb41633bd833288c411c8ebf7c"
TEXT = "3bc64f22b0f85a6d3855f64682fd0d6cefcbd3038166bdf261194841fc64c218"
ITEMS = 1267
CONTROL = 24
FORMATS = F16, Q8, Q4 = ("f16", "q8_0", "q4_0")
# Interleave validation items by row number. Each order appears once.
ORDER = (
    (F16, Q8, Q4),
    (Q8, Q4, F16),
    (Q4, F16, Q8),
    (Q4, Q8, F16),
    (Q8, F16, Q4),
    (F16, Q4, Q8),
)
TESTS = [(i, fmt, 8) for i, block in enumerate(ORDER) for fmt in block] + [(6, F16, 1)]
# Number of rows, input tokens decoded, suffix tokens scored, longest complete sentence.
# These come from --inspect with the pinned Qwen4 tokenizer, before any scoring.
PLAN = (
    (212, 8966, 2428, 35),
    (211, 8828, 2298, 37),
    (211, 8953, 2262, 35),
    (211, 8829, 2418, 33),
    (211, 8605, 2436, 32),
    (211, 8930, 2358, 37),
    (24, 999, 272, 35),
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def prepare(data):
    """Build paired inputs from the pinned CSV. No answer key goes to the scorer."""
    require(sha(data) == SOURCE, "Use the pinned validation CSV")
    lines, labels = [], []
    for row in csv.reader(io.StringIO(data.decode("utf-8"), newline=""), strict=True):
        if not row:
            continue
        i, sentence, first, second, gold = row
        require(
            i == str(len(lines)) and gold in ("1", "2"), "Bad item number or target"
        )
        prefix, suffix = sentence.split("_")
        fields = [prefix + first, prefix + second, suffix.strip()]
        require(
            first != second
            and all(v and not re.search(r"[\n\r\t\0]", v) for v in fields),
            "Invalid input text",
        )
        lines.append(("\t".join(fields) + "\n").encode())
        labels.append(int(gold))
    require(
        len(lines) == ITEMS and sha(b"".join(lines)) == TEXT,
        "Unexpected formatted data",
    )
    require(
        labels.count(1) == 628 and labels.count(2) == 639,
        "Unexpected target distribution",
    )
    return lines, labels


def indices(block):
    if block == len(ORDER):
        return list(range(CONTROL))
    require(0 <= block < len(ORDER), "Unexpected partition")
    return list(range(block, ITEMS, len(ORDER)))


def formatted(lines, block):
    return b"".join(lines[i] for i in indices(block))


def check_log(text, fmt, lanes, expected):
    for name, value in (
        ("n_seq_max", lanes),
        ("n_ctx", 256 * lanes),
        ("n_ctx_seq", 256),
        ("n_batch", 128),
        ("n_ubatch", 128),
        ("kv_unified", "false"),
        ("flash_attn", "enabled"),
    ):
        require(
            re.findall(rf"llama_context: {name}\s*=\s*(\S+)", text) == [str(value)],
            "Bad setting " + name,
        )
    require(
        "CPU_REPACK model buffer" not in text
        and "LLAMA_ATTN_ROT_DISABLE" not in text
        and "non-consecutive token position" not in text,
        "Wrong model or attention settings",
    )
    caches = re.findall(
        r"llama_kv_cache: size =\s*[\d.]+ MiB [^\n]+?K \((\w+)\):\s*[\d.]+ MiB, V \((\w+)\):",
        text,
    )
    require(
        caches
        and len(caches) == text.count("llama_kv_cache: size =")
        and all(a == b == fmt for a, b in caches),
        "Different cache types",
    )
    shape = re.findall(
        r"^items=(\d+) vocabulary=(\d+) decode=(\d+) targets=(\d+) longest=(\d+)$",
        text,
        re.M,
    )
    final = re.findall(r"^done batches=(\d+) decoded=(\d+) scored=(\d+)$", text, re.M)
    require(len(shape) == len(final) == 1, "Missing score log")
    n, width, tokens, targets, longest = map(int, shape[0])
    batches, seen, scored = map(int, final[0])
    require(
        (n, tokens, targets, longest) == expected
        and width == 248320
        and tokens == seen
        and targets == scored
        and math.ceil(2 * n / lanes) <= batches <= 2 * n,
        "Wrong token or batch counts",
    )
    return dict(items=n, decoded=seen, scored=scored, longest=longest, batches=batches)


def parse_scores(path, ids, counts):
    choices = {}
    with path.open(newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        require(
            next(reader, None) == ["item", "choice", "prefix", "targets", "nll"],
            "Wrong score columns",
        )
        for record in reader:
            i, j, prefix, width, number = record
            i, j, prefix, width = map(int, (i, j, prefix, width))
            value = float(number)
            require(
                0 <= i < len(ids) and j in (1, 2) and (i, j) not in choices,
                "Unknown or repeated score",
            )
            require(
                prefix >= 1
                and width >= 1
                and prefix + width <= 129
                and math.isfinite(value)
                and value >= 0,
                "Bad score",
            )
            choices[i, j] = (prefix, width, value)
    require(
        len(choices) == 2 * len(ids) == 2 * counts["items"], "Incomplete score file"
    )
    require(
        sum(p + n - 1 for p, n, _ in choices.values()) == counts["decoded"]
        and sum(n for _, n, _ in choices.values()) == counts["scored"]
        and max(p + n for p, n, _ in choices.values()) == counts["longest"],
        "Score file has different lengths",
    )
    result = {}
    for i, original in enumerate(ids):
        a, b = choices[i, 1], choices[i, 2]
        require(a[1] == b[1], "Mismatched suffix lengths")
        # A positive margin favors the first option. Exact ties go to the first option.
        result[original] = (a[0], b[0], a[1], b[2] - a[2])
    return result


def compare(candidate, baseline, labels):
    require(set(candidate) == set(baseline) and candidate, "Unpaired items")
    gained, lost, ties = [], [], []
    correct = 0
    for i, row in sorted(candidate.items()):
        ref = baseline[i]
        require(
            row[:3] == ref[:3] and 0 <= i < len(labels), "Different prompts or targets"
        )
        hit = (1 if row[3] >= 0 else 2) == labels[i]
        before = (1 if ref[3] >= 0 else 2) == labels[i]
        correct += hit
        if row[3] == 0:
            ties.append(i)
        if hit and not before:
            gained.append(i)
        if before and not hit:
            lost.append(i)
    return dict(
        items=len(candidate),
        correct=correct,
        changed=len(gained) + len(lost),
        gained=gained,
        lost=lost,
        ties=ties,
    )


def summarize(rows, labels):
    full = set(range(ITEMS))
    require(
        set(rows) == {*FORMATS, "serial"}
        and set(rows["serial"]) == set(range(CONTROL)),
        "Incomplete comparisons",
    )
    require(all(set(rows[fmt]) == full for fmt in FORMATS), "Missing evaluation item")
    keys = [(F16, F16), (Q8, F16), (Q4, F16), (Q4, Q8)]

    def results(ids):
        def subset(fmt):
            return {i: rows[fmt][i] for i in ids}

        return [
            dict(cache=f, reference=r, **compare(subset(f), subset(r), labels))
            for f, r in keys
        ]

    before = {i: rows[F16][i] for i in rows["serial"]}
    control = compare(rows["serial"], before, labels)
    control["max_abs_margin_change"] = max(
        abs(rows["serial"][i][3] - before[i][3]) for i in before
    )
    return dict(
        overall=results(range(ITEMS)),
        blocks=[results(indices(i)) for i in range(len(ORDER))],
        serial_f16=control,
    )


def protocol(binary):
    return dict(
        schema=1,
        runner_sha256=digest(Path(__file__)),
        measurement_sha256=digest(Path(large.__file__)),
        helper_sha256=digest(Path(large.kv_check.__file__)),
        manifest_sha256=digest(large.MANIFEST),
        scorer_sha256=digest(Path(__file__).with_name("wino_score.cpp")),
        binary_sha256=binary,
        input_sha256=SOURCE,
        formatted_sha256=TEXT,
        threads=large.THREADS,
        tests=[list(t) for t in TESTS],
    )


def files(args):
    model = large.kv_check.inputs(args.model, args.csv)
    refs = large.SPEC["models"]["qwen4"]["files"]
    require(len(model) == len(refs) + 1, "Expected both compact shards")
    paths = [*model, args.binary, *[args.runtime / k for k in large.SPEC["runtime"]]]
    stamps = large.kv_check.stamp(paths)
    for path, ref in zip(model[:-1], refs, strict=True):
        require(
            path.stat().st_size == ref["bytes"] and digest(path) == ref["sha256"],
            "Wrong Qwen4 build",
        )
    for name, expected in large.SPEC["runtime"].items():
        require(digest(args.runtime / name) == expected, "Different runtime")
    require(
        digest(args.csv) == SOURCE and large.kv_check.stamp(paths) == stamps,
        "Input changed",
    )
    return paths, stamps


def checkpoint(args, n, case, lines, env, locks):
    block, fmt, lanes = case
    stem = args.out / f"{n:02d}-{block}-{fmt}-{lanes}"
    text, log, score, receipt, record = [
        stem.with_suffix(ext) for ext in (".txt", ".log", ".tsv", ".exit", ".json")
    ]
    raw = formatted(lines, block)
    if not log.exists():
        require(
            not args.check
            and not any(
                p.exists() or p.is_symlink()
                for p in (text, log, score, receipt, record)
            ),
            "Inspect incomplete files before continuing",
        )
        with text.open("xb") as f:
            f.write(raw)
        command = [
            args.binary,
            args.model,
            text,
            fmt,
            str(large.THREADS),
            str(lanes),
            score,
        ]
        meta = large.measure(args, command, env, log, locks)
        if score.is_file():
            meta["scores_sha256"] = digest(score)
        large.write(receipt, meta)
    require(
        receipt.is_file() and text.read_bytes() == raw,
        "Incomplete run or changed inputs",
    )
    meta = json.loads(receipt.read_bytes())
    require(meta["log_sha256"] == digest(log), "Log changed")
    result = dict(block=block, cache=fmt, sequences=lanes, **meta)
    rows = {}
    if meta["exit"] or meta["stop"]:
        result["status"] = meta["stop"] or "evaluation_error"
    else:
        require(digest(score) == meta["scores_sha256"], "Scores changed")
        counts = check_log(log.read_text(errors="replace"), fmt, lanes, PLAN[block])
        rows = parse_scores(score, indices(block), counts)
        result.update(status="ok", **counts)
    require(not args.check or record.is_file(), "No saved checkpoint")
    large.confirm(record, result)
    return result, rows


def run(args, locks=()):
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    lines, labels = prepare(args.csv.read_bytes())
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
        if args.check:
            identity = protocol(json.loads(spec.read_bytes())["binary_sha256"])
        else:
            require(large.space_problem(args) is None, "Insufficient resources")
            paths, stamps = files(args)
            env = large.environment(args.runtime)
            identity = protocol(digest(args.binary))
        large.confirm(spec, identity)
        records = []
        values = {fmt: {} for fmt in (*FORMATS, "serial")}
        for n, case in enumerate(TESTS, 1):
            if not args.check:
                require(stamps == large.kv_check.stamp(paths), "Input changed")
            row, results = checkpoint(
                args, n, case, lines, env, (*locks, lock.fileno())
            )
            if not args.check:
                require(stamps == large.kv_check.stamp(paths), "Input changed")
                print(n, *case, row["status"], flush=True)
            records.append(row)
            if row["status"] != "ok":
                break
            key = case[1] if case[2] > 1 else "serial"
            require(not values[key].keys() & results.keys(), "Row repeated")
            values[key].update(results)
        report = dict(
            **identity,
            results=records,
            omitted=[list(c) for c in TESTS[len(records) :]],
        )
        if all(r["status"] == "ok" for r in records) and not report["omitted"]:
            report.update(summarize(values, labels))
        large.confirm(final, report)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--csv", required=True, type=Path)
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
    if not args.check and not (args.binary and args.model and args.runtime):
        parser.error("Supply --binary, --model and --runtime for new measurements")
    if not args.check:
        args.binary = args.binary.absolute()
    report = run(args)
    if "overall" not in report:
        raise SystemExit("Incomplete run. Inspect records before continuing.")
    for row in report["overall"]:
        print(
            row["cache"],
            "vs",
            row["reference"],
            "correct",
            row["correct"],
            "of",
            row["items"],
            "changed",
            row["changed"],
        )


if __name__ == "__main__":
    main()
