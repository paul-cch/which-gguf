"""Recompute the 400 Glimmer scores and both agreement columns from private checkpoints.

Run on the machine that holds ChartQA and the normalized responses. Only the
CSV digest and counts leave this script. It does not import the inference code.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

VARIANTS = ("int4", "compact", "bf16", "wide")
SIGNATURE = [
    "70ed81e32ded506c82d4a8681719333684382f4cc65d6d5c8a459663d8871357",
    "b7204df2d650a0edee7752b92be72098ce032117d3f6fb71e389500093c83de1",
    "19ccd1ec548277e966127b5475ec2569f81815ca40da568b8423ccd7c9f30e7e",
    "256",
    "False",
    "f2e16f3fdda411b990fb04526c3515382f00a2fe6e30a0e3bfeeebdb2afc8f98",
    "efcf31333368c485eb569ec7bd4cc3694bd0e8e1a06c503124b51d27c924491d",
]


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def number(text):
    value, percent = text.removesuffix("%"), text.endswith("%")
    try:
        n = float(value)
    except ValueError:
        return None
    if not math.isfinite(n):
        return None
    return n / 100 if percent else n


def score(text, target):
    expected = target.lower().strip()
    exact = text == expected
    a, b = number(text), number(expected)
    if a is None or b is None or b == 0:
        return exact, exact
    return exact, abs(b - a) / abs(b) <= 0.05


def cases(test):
    require(digest(test) == SIGNATURE[-1], "Different test file")
    data = pq.ParquetFile(test)
    group = data.read(columns=["human_or_machine"]).column(0).to_pylist()
    require(Counter(group) == {0: 1250, 1: 1250}, "Question groups changed")
    by_group = []
    for category in range(2):
        ranked = sorted(
            (hashlib.sha256(b"which-gguf-chartqa-v1/" + str(i).encode()).hexdigest(), i)
            for i, g in enumerate(group)
            if g == category
        )
        by_group.append([j for _, j in ranked[:50]])
    order = [i for pair in zip(*by_group, strict=True) for i in pair]
    requested = set(order)
    selected = {}
    offset = 0
    for batch in data.iter_batches(
        batch_size=32, columns=["image", "label"], use_threads=False
    ):
        for j in range(len(batch)):
            i = offset + j
            if i in requested:
                (label,) = batch.column(1)[j].as_py()
                img = batch.column(0)[j].as_py()["bytes"]
                selected[i] = (
                    ("human", "machine")[group[i]],
                    hashlib.sha256(img).hexdigest(),
                    label,
                )
        offset += len(batch)
    require(offset == 2500 and set(selected) == requested, "Incomplete sample")
    return [(i, *selected[i]) for i in order]


def audit(test, private):
    chosen = cases(test)
    report = private / "chartqa.csv"
    with report.open(newline="") as stream:
        actual = list(csv.DictReader(stream))
    require(len(actual) == len(list(private.glob("*.json"))) == 400, "Incomplete run")
    require(not any(private.glob("*.partial")), "Unfinished answers")
    pos = 0
    for index, group, image, label in chosen:
        saved = {}
        for key in VARIANTS:
            path = private / f"{key}-{index}.json"
            require(
                path.is_file()
                and not path.is_symlink()
                and path.stat().st_size < 16384,
                "Missing answer",
            )
            saved[key] = json.loads(path.read_bytes())
        for key, item in saved.items():
            text = item["answer"]
            require(
                isinstance(text, str) and text == text.lower().strip(),
                "Expected normalized answer",
            )
            exact, relaxed = score(text, label)
            check = dict(
                row=index,
                group=group,
                image_sha256=image,
                variant=key,
                cap=256,
                empty=not text,
                exact=exact,
                relaxed=relaxed,
                prompt_tokens=saved["int4"]["prompt_tokens"],
                completion_tokens=item["completion_tokens"],
                length_limit=item["length_limit"],
                seconds=item["seconds"],
                server_peak_kib=item["server_peak_kib"],
            )
            require(
                item == dict(check, answer=text, signature=SIGNATURE),
                "Unexpected checkpoint or score",
            )
            require(
                0 < check["prompt_tokens"] < 4096
                and 0 <= check["completion_tokens"] <= 64
                and type(check["length_limit"]) is bool
                and math.isfinite(check["seconds"])
                and check["seconds"] > 0
                and check["server_peak_kib"] > 0,
                "Invalid runtime counts",
            )
            check.update(
                matches_int4=text == saved["int4"]["answer"],
                matches_bf16=text == saved["bf16"]["answer"],
            )
            require(
                actual[pos] == {name: str(value) for name, value in check.items()},
                "Public record mismatch",
            )
            pos += 1
    return dict(
        sha256=digest(report),
        cases=pos,
        questions=len(chosen),
        images=len({x[2] for x in chosen}),
        references=["int4", "bf16"],
        audit_sha256=digest(Path(__file__)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.test, args.private), sort_keys=True))


if __name__ == "__main__":
    main()
