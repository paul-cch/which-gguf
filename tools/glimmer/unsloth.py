"""Measure answer changes for the three published Unsloth vision files."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path

import answers
import audit
from audit import digest, require

FILES = {
    "bf16": answers.PROJECTORS["bf16"],
    "q8_0": (
        "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf",
        "c4710bf65bd1434e801932207a8912944b0b00153c748949fd76b266f7e5eb48",
    ),
    "q4_k_m": (
        "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
        "117d56155de6e58119cc05d29ec1a7a9870c27430ec519648c3323bd3179a629",
    ),
}
AUDIT = "2ca939d0486d8236dd7ce687268c9586b95a2790b225acf710c97e7a8e5c37e1"


def signature(key):
    return [*audit.SIGNATURE, digest(Path(__file__)), FILES[key][1]]


def checkpoint(folder, key, i, original):
    path = folder / f"{key}-{i}.json"
    require(
        path.is_file() and not path.is_symlink() and path.stat().st_size < 16384,
        "Expected a small private result",
    )
    row = json.loads(path.read_bytes())
    expected = audit.SIGNATURE if original else signature(key)
    require(row["signature"] == expected, "Different models or code")
    return row


def verify_row(row, key, case, tokens):
    i, group, image, target = case
    text = row["answer"]
    require(isinstance(text, str) and text == text.lower().strip(), "Bad answer")
    exact, relaxed = audit.score(text, target)
    expect = dict(
        row=i,
        group=group,
        image_sha256=image,
        variant=key,
        cap=256,
        empty=not text,
        exact=exact,
        relaxed=relaxed,
        prompt_tokens=tokens,
    )
    require(all(row[k] == v for k, v in expect.items()), "Mismatched question or score")
    require(
        type(tokens) is int
        and 0 < tokens < 4096
        and type(row["completion_tokens"]) is int
        and 0 <= row["completion_tokens"] <= 64
        and type(row["length_limit"]) is bool
        and math.isfinite(row["seconds"])
        and row["seconds"] > 0
        and type(row["server_peak_kib"]) is int
        and row["server_peak_kib"] > 0,
        "Bad counts",
    )
    # Explicit public fields only. Never copy out the normalized answer.
    for field in ("completion_tokens", "length_limit", "seconds", "server_peak_kib"):
        expect[field] = row[field]
    return expect


def records(test, folder, baseline):
    result = []
    chosen = audit.cases(test)
    require(len(chosen) == 100, "Missing questions")
    for case in chosen:
        items = {}
        for key in FILES:
            original = key == "bf16" and baseline is not None
            source = baseline if original else folder
            items[key] = checkpoint(source, key, case[0], original)
        for key, row in items.items():
            public = verify_row(row, key, case, items["bf16"]["prompt_tokens"])
            for other in ("bf16", "q8_0"):
                public[f"matches_{other}"] = row["answer"] == items[other]["answer"]
            result.append(public)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--files", type=Path, required=True)
    cli.add_argument("--server", type=Path, required=True)
    cli.add_argument("--private", type=Path, required=True)
    cli.add_argument("--baseline", type=Path)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    args.cap = 256
    os.umask(0o077)
    test = args.files / "chartqa.parquet"
    require(digest(Path(audit.__file__)) == AUDIT, "Use the pinned scoring code")
    require(
        [digest(Path(p)) for p in (answers.__file__, answers.qa.__file__)]
        == audit.SIGNATURE[1:3],
        "Use the pinned inference and sample code",
    )
    if args.baseline is not None:
        require(args.baseline.resolve() != args.private.resolve(), "Use a new folder")
        audit.audit(test, args.baseline)
    output = args.private / "unsloth-chartqa.csv"
    if not args.check:
        require(not output.exists(), "Results exist. Use --check to verify them.")
        args.private.mkdir(parents=True, mode=0o700, exist_ok=True)
    require(
        args.private.is_dir()
        and not args.private.is_symlink()
        and not args.private.stat().st_mode & 0o077,
        "Use a private working directory",
    )
    if not args.check:
        require(digest(args.server) == audit.SIGNATURE[0], "Use llama-server b13638")
        require(digest(args.files / answers.TEXT) == answers.TEXT_SHA, "Wrong model")
        cases = answers.qa.sample(test, 50)
        answers.PROJECTORS.update(FILES)
        for key in FILES:
            if key == "bf16" and args.baseline is not None:
                continue
            answers.run(args, key, cases, signature(key))
    rows = records(test, args.private, args.baseline)
    if not args.check:
        with output.open("x", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(rows[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)
    with output.open(newline="") as stream:
        require(
            list(csv.DictReader(stream))
            == [{k: str(v) for k, v in r.items()} for r in rows],
            "Results differ from the private checkpoints",
        )
    print(json.dumps({"sha256": digest(output), "rows": len(rows)}))


if __name__ == "__main__":
    main()
