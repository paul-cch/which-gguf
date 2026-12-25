"""Check paired WinoGrande decisions and export public counts without prompts or logits."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

if __package__:
    from . import large_results as memory
    from . import wino
else:
    import large_results as memory
    import wino

require = wino.require
PAGE = memory.DATA.parent / "docs" / "kv-precision"
REPORT = memory.DATA / "winogrande-cache.json"
PARQUET = memory.DATA / "winogrande_cache.parquet"
F16, Q8, Q4 = wino.FORMATS
PAIRS = ((F16, F16), (Q8, F16), (Q4, F16), (Q4, Q8))
LISTS = ("gained", "lost", "ties")
COUNTS = ("items", "correct", "changed")
RUN_FIELDS = {
    "block",
    "cache",
    "sequences",
    "status",
    "exit",
    "stop",
    "batches",
    "items",
    "decoded",
    "scored",
    "longest",
    "peak_kib",
    "seconds",
    "log_sha256",
    "scores_sha256",
}


def is_hash(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value)


def validate_runs(report):
    identity = wino.protocol(report["binary_sha256"])
    require(is_hash(identity["binary_sha256"]), "Invalid binary hash")
    fields = {"omitted", "results", "serial_f16", "blocks", "overall"}
    require(
        {k: v for k, v in report.items() if k not in fields} == identity,
        "Different scorer, input or protocol",
    )
    require(
        report["omitted"] == [] and len(report["results"]) == len(wino.TESTS),
        "Incomplete measurements",
    )
    logs = set()
    for case, run in zip(wino.TESTS, report["results"], strict=True):
        block, _, lanes = case
        require(
            set(run) == RUN_FIELDS
            and tuple(run[k] for k in ("block", "cache", "sequences")) == case
            and run["status"] == "ok"
            and run["exit"] == 0
            and not run["stop"],
            "Unexpected or unsuccessful run",
        )
        require(
            all(
                type(run[k]) is int
                for k in (
                    "items",
                    "decoded",
                    "scored",
                    "longest",
                    "batches",
                    "peak_kib",
                )
            )
            and tuple(run[k] for k in ("items", "decoded", "scored", "longest"))
            == wino.PLAN[block]
            and math.ceil(2 * run["items"] / lanes)
            <= run["batches"]
            <= 2 * run["items"]
            and run["peak_kib"] > 0
            and 0 < run["seconds"] < math.inf,
            "Unexpected batch or token counts",
        )
        require(
            is_hash(run["scores_sha256"])
            and is_hash(run["log_sha256"])
            and run["log_sha256"] not in logs,
            "Invalid or duplicate measurement log",
        )
        logs.add(run["log_sha256"])


def check_comparison(row, ids, before):
    n = len(ids)
    require(
        all(type(row[k]) is int and 0 <= row[k] <= n for k in COUNTS)
        and row["items"] == n
        and 0 <= before <= n,
        "Invalid count",
    )
    for k in LISTS:
        values = row[k]
        require(
            all(type(i) is int and i in ids for i in values)
            and values == sorted(set(values)),
            "Unordered, repeated or out-of-group item",
        )
    gained, lost, ties = (set(row[k]) for k in LISTS)
    require(
        not gained & lost
        and row["changed"] == len(gained) + len(lost)
        and len(gained) <= n - before
        and len(lost) <= before
        and row["correct"] == before + len(gained) - len(lost),
        "Inconsistent gains or losses",
    )
    return gained, lost, ties


def check_group(rows, ids):
    """For two options, a flip always changes correctness. Rebuild Q4 vs Q8 by item."""
    require(len(rows) == len(PAIRS), "Missing comparison")
    before = {}
    sets = []
    for row, (fmt, ref) in zip(rows, PAIRS, strict=True):
        require(
            set(row) == {"cache", "reference", *COUNTS, *LISTS}
            and (row["cache"], row["reference"]) == (fmt, ref),
            "Wrong comparison or unexpected fields",
        )
        before.setdefault(fmt, row["correct"])
        require(row["correct"] == before[fmt], "Inconsistent accuracy")
        sets.append(check_comparison(row, ids, before[ref]))
    (g0, l0, t0), (g8, l8, t8), (g4, l4, t4), (g48, l48, t48) = sets
    require(not g0 and not l0, "F16 compared to itself")
    wrong, right = g8 | g4, l8 | l4
    require(
        not wrong & right
        and len(right) <= before[F16] <= len(ids) - len(wrong)
        and g48 == (g4 - g8) | (l8 - l4)
        and l48 == (l4 - l8) | (g8 - g4),
        "Incompatible decisions for the same items",
    )
    require(
        t4 == t48
        and not (
            (t0 & t4 & (g4 | l4)) | (t0 & t8 & (g8 | l8)) | (t4 & t8 & (g48 | l48))
        ),
        "Inconsistent ties",
    )
    return wrong, right, t0


def check_control(control, groups):
    """Check that the 24-item serial run is consistent with the batched reference."""
    require(
        set(control) == {*COUNTS, *LISTS, "max_abs_margin_change"},
        "Wrong control fields",
    )
    margin = control["max_abs_margin_change"]
    require(
        0 <= margin < math.inf and (margin or not control["changed"]),
        "Invalid serial margin change",
    )
    ids = set(wino.indices(len(wino.ORDER)))
    reference = control["correct"] - len(control["gained"]) + len(control["lost"])
    g, l, ties = check_comparison(control, ids, reference)
    lo = hi = 0
    for i, block in enumerate(groups):
        block_ids = set(wino.indices(i))
        wrong, right, tied = check_group(block, block_ids)
        wrong |= g & block_ids
        right |= l & block_ids
        require(
            not wrong & right and not ties & tied & (g | l),
            "Contradictory serial changes",
        )
        hits = block[0]["correct"]
        subset, rest = block_ids & ids, block_ids - ids
        least = max(len(right & subset), hits - len(rest - wrong))
        most = min(len(subset - wrong), hits - len(right & rest))
        require(least <= most, "Impossible serial group")
        lo += least
        hi += most
    require(lo <= reference <= hi, "Impossible serial reference")
    return reference


def export(report):
    validate_runs(report)
    blocks = report["blocks"]
    require(len(blocks) == len(wino.ORDER), "Missing group")
    overall = report["overall"]
    check_group(overall, set(range(wino.ITEMS)))
    serial = report["serial_f16"]
    serial_before = check_control(serial, blocks)
    for i, row in enumerate(overall):
        require(
            all(sum(group[i][k] for group in blocks) == row[k] for k in COUNTS)
            and all(
                sorted(j for group in blocks for j in group[i][k]) == row[k]
                for k in LISTS
            ),
            "Groups do not reproduce the overall comparison",
        )
    model = wino.large.SPEC["models"]["qwen4"]
    meta = {
        "repo_id": model["repo_id"],
        "revision": model["revision"],
        "quant": model["quant"],
        "input_sha256": wino.SOURCE,
        "runtime_revision": memory.mixed.REV,
        "threads": wino.large.THREADS,
    }
    counts = []
    for index, group in enumerate([overall, *blocks]):
        scores = {r["cache"]: r["correct"] for r in group}
        for row in group:
            counts.append(
                dict(
                    **meta,
                    group="all" if not index else str(index - 1),
                    cache=row["cache"],
                    reference=row["reference"],
                    items=row["items"],
                    correct=row["correct"],
                    reference_correct=scores[row["reference"]],
                    changed=row["changed"],
                    gained=len(row["gained"]),
                    lost=len(row["lost"]),
                    ties=len(row["ties"]),
                    net=row["correct"] - scores[row["reference"]],
                )
            )
    data = dict(
        **meta,
        report_sha256=hashlib.sha256(memory.canonical(report)).hexdigest(),
        overall=overall,
        serial_f16=dict(**serial, reference_correct=serial_before),
        groups=blocks,
    )
    return counts, data


def main():
    import pyarrow as pa
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    report = json.loads(args.report.read_bytes())
    rows, data = export(report)
    outputs = {
        REPORT: memory.canonical(report),
        PAGE / "winogrande.csv": memory.mixed.csv_bytes(rows),
        PAGE / "winogrande.js": b"window.winoStudy = "
        + memory.canonical(data).rstrip()
        + b";\n",
    }
    if args.write:
        for path, body in outputs.items():
            path.write_bytes(body)
        pq.write_table(pa.Table.from_pylist(rows), PARQUET, compression="zstd")
    for path, body in outputs.items():
        require(path.read_bytes() == body, "Unexpected bytes in " + path.name)
    require(pq.read_table(PARQUET).to_pylist() == rows, "Parquet mismatch")
    print(len(report["results"]), "runs,", len(rows), "paired comparison rows")
    print("WinoGrande", data["report_sha256"])


if __name__ == "__main__":
    main()
