"""Rebuild the four published prompts and verify the Puli retrieval report offline."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import bundle
import probe

LENGTHS = (2048, 130560, 500000, 1000000)
KIT = "f017f5e189b5efc26c999fb92c4eb61d80de796e5a7ca7eea10d7e207100b64a"
MANIFEST = "7c235a38fe40f359b80ef670e48be79afeb74d3de9c7469c82f46d4b6f148324"
MARKS = ("Cedar", "Orchid", "Sparrow")
INPUTS = json.loads((HERE / "prompts.json").read_bytes())
COLUMNS = [
    "prompt_tokens",
    "status",
    "records",
    "prompt_sha256",
    "cedar_offset",
    "orchid_offset",
    "sparrow_offset",
    "cedar_found",
    "orchid_found",
    "sparrow_found",
    "codes_in_order",
    "exact",
    "final_answer",
    "finish",
    "generated_tokens",
    "peak_pytorch_gb",
    "elapsed_seconds",
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def prompts():
    require(
        sha((HERE / "prompts.json").read_bytes()) == MANIFEST, "Changed prompt keys"
    )
    require(
        sha(bundle.bundle()) == KIT, "Use the prompt kit published before inference"
    )
    result = {}
    for length in LENGTHS:
        text, d = probe.example(length)
        b = text.encode()
        require(sha(b) == d["prompt_sha256"], "Different prompt bytes")
        rows = text.splitlines()[1 : d["records"] + 1]
        require(len(rows) == d["records"], "Truncated register")
        labels = set()
        codes = set()
        for row in rows:
            match = re.fullmatch(
                r"Record ([1-4][0-9]{5}|Cedar|Orchid|Sparrow) \| code ([5-9][0-9]{5})\.",
                row,
            )
            require(match is not None, "Unexpected record")
            labels.add(match[1])
            codes.add(match[2])
        require(len(rows) == len(labels) == len(codes), "Duplicated code or label")
        for code, i, mark in zip(d["expected"], d["target_rows"], MARKS, strict=True):
            require(
                rows[i] == f"Record {mark} | code {code}." and text.count(code) == 1,
                "Wrong target",
            )
        require(d["expected"] == INPUTS["2048"]["expected"], "Different targets")
        result[length] = b
    return result


def finite(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def check(report):
    hp = report["settings"]
    require(
        report["model"] == probe.lp.REPO
        and report["revision"] == probe.lp.REVISION
        and report["kit_sha256"] == KIT
        and report["credit"] == probe.lp.CREDIT,
        "Different model or runner",
    )
    require(
        hp == {"prefill": 2048, "reply_cap": 512, "effort": "low"},
        "Different generation settings",
    )
    env = report["environment"]
    require(
        "A100" in env["gpu"]
        and env["transformers"] == "5.25.1"
        and env["torch"].startswith("2.14.0"),
        "Different test environment",
    )
    require(
        [x["prompt_tokens"] for x in report["runs"]] == list(LENGTHS),
        "Missing or reordered lengths",
    )
    stopped = False
    for run in report["runs"]:
        n = run["prompt_tokens"]
        require(
            type(n) is int and run["prompt_sha256"] == INPUTS[str(n)]["prompt_sha256"],
            "Unexpected input",
        )
        status = run["status"]
        if status != "completed":
            require(
                set(run) == {"status", "prompt_tokens", "prompt_sha256"},
                "Unexpected score for missing result",
            )
            require(
                status == "not_run"
                if stopped
                else status in ("timeout", "failed", "budget", "interrupted"),
                "Unexpected stop reason",
            )
            stopped = True
            continue
        require(not stopped, "Result after stop")
        require(
            set(run)
            == {
                "status",
                "prompt_tokens",
                "prompt_sha256",
                "found",
                "exact",
                "codes_in_order",
                "final_answer",
                "finish",
                "generated_tokens",
                "peak_pytorch_gb",
                "elapsed_seconds",
            },
            "Check result fields",
        )
        found = run["found"]
        require(
            type(found) is list
            and len(found) == 3
            and all(
                type(x) is bool
                for x in [
                    *found,
                    run["exact"],
                    run["codes_in_order"],
                    run["final_answer"],
                ]
            ),
            "Malformed score",
        )
        require(
            not run["exact"] or run["codes_in_order"], "Wrong order on exact result"
        )
        require(not run["codes_in_order"] or all(found), "Missing code")
        require(run["final_answer"] or not any(found), "Ungradable answer")
        tokens = run["generated_tokens"]
        require(
            type(tokens) is int
            and 0 <= tokens <= hp["reply_cap"]
            and run["finish"] == ("budget" if tokens == hp["reply_cap"] else "stop"),
            "Wrong token count",
        )
        require(
            finite(run["peak_pytorch_gb"]) and finite(run["elapsed_seconds"]),
            "Invalid time or allocation",
        )
    return report


def to_csv(report):
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(COLUMNS)
    for row in check(report)["runs"]:
        n = row["prompt_tokens"]
        doc = INPUTS[str(n)]
        writer.writerow(
            [
                n,
                row["status"],
                doc["records"],
                doc["prompt_sha256"],
                *doc["record_token_offsets"],
                *row.get("found", [""] * 3),
                *[row.get(k, "") for k in COLUMNS[10:]],
            ]
        )
    return out.getvalue().encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--out",
        type=Path,
        help="Write the four prompts and summary CSV to a new directory",
    )
    parser.add_argument("--report", type=Path, default=HERE / "retrieval.json")
    args = parser.parse_args()
    print(probe.lp.CREDIT)
    report = check(json.loads(args.report.read_bytes()))
    data = prompts()
    if args.out:
        args.out.mkdir()
        for n, b in data.items():
            (args.out / f"puli-{n}.txt").write_bytes(b)
        (args.out / "retrieval.csv").write_bytes(to_csv(report))
    for row in report["runs"]:
        n = row["prompt_tokens"]
        print(
            f"{n:,}",
            row["status"],
            f"{sum(row['found'])}/3 found, exact={row['exact']}"
            if row["status"] == "completed"
            else "no score",
        )
    print("Verified prompt bytes and report consistency. No inference run.")


if __name__ == "__main__":
    main()
