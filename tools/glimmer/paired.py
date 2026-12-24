"""Join two audited Glimmer runs, comparing answers locally without exporting text."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import re
from pathlib import Path

ORIGINAL = ("int4", "compact", "bf16", "wide")
FOLLOWUP = {"bf16": "bf16", "q8_0": "q8", "q4_k_m": "q4"}
VARIANTS = (*ORIGINAL, "q8", "q4")
PAIRS = tuple(itertools.combinations(VARIANTS, 2))
FIELDS = (
    "row",
    "group",
    "image_sha256",
    "variant",
    "cap",
    "empty",
    "exact",
    "relaxed",
    "prompt_tokens",
    "completion_tokens",
    "length_limit",
    "seconds",
    "server_peak_kib",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path, variants, references):
    fields = {*FIELDS, *("matches_" + k for k in references)}
    with path.open(newline="", encoding="utf-8") as f:
        data = csv.DictReader(f)
        require(
            set(data.fieldnames or []) == fields
            and len(data.fieldnames) == len(fields),
            "Unexpected input columns",
        )
        observed = {}
        for r in data:
            require(
                set(r) == fields
                and None not in r.values()
                and r["variant"] in variants,
                "Invalid source row",
            )
            require(re.fullmatch(r"[0-9]+", r["row"]), "Invalid row number")
            key = int(r["row"]), r["variant"]
            require(key not in observed, "Repeated observation")
            observed[key] = r
    require(len(observed) == 100 * len(variants), "Wrong trial count")
    return observed


def sources(first, second):
    a = read(first, ORIGINAL, ("int4", "bf16"))
    b = read(second, FOLLOWUP, ("bf16", "q8_0"))
    ids = [i for i, v in a if v == "bf16"]
    require(len(ids) == 100, "Unexpected reference count")
    for i in ids:
        require(
            all((i, v) in a for v in ORIGINAL) and all((i, v) in b for v in FOLLOWUP),
            "The two samples differ",
        )
        ref = a[i, "bf16"]
        require(
            all(ref[f] == b[i, "bf16"][f] for f in FIELDS),
            "The follow-up did not reuse the original BF16 observation",
        )
        family = {k: a[i, k] for k in ORIGINAL}
        family.update(
            {key: b[i, name] for name, key in FOLLOWUP.items() if key != "bf16"}
        )
        for r in family.values():
            require(
                all(
                    r[f] == ref[f]
                    for f in ("row", "group", "image_sha256", "cap", "prompt_tokens")
                ),
                "Different inputs",
            )
            require(
                r["group"] in {"human", "machine"}
                and re.fullmatch(r"[a-f0-9]{64}", r["image_sha256"])
                and r["cap"] == "256"
                and all(
                    r[f] in {"True", "False"}
                    for f in ("empty", "exact", "relaxed", "length_limit")
                )
                and all(
                    re.fullmatch(r"[0-9]+", r[f])
                    for f in ("prompt_tokens", "completion_tokens", "server_peak_kib")
                )
                and re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", r["seconds"]),
                "Unexpected public field",
            )
        yield i, family, b[i, "bf16"]["matches_q8_0"]


def compare_private(original, followup):
    """Return one bit per pair and question, in PAIRS order."""
    earlier = original / "chartqa.csv"
    later = followup / "unsloth-chartqa.csv"
    flags = {}
    for i, family, _ in sources(earlier, later):
        answers = {}
        for key, row in family.items():
            folder = original if key in ORIGINAL else followup
            path = folder / f"{row['variant']}-{i}.json"
            require(
                path.is_file()
                and not path.is_symlink()
                and path.stat().st_size < 16384,
                "Missing or unexpected checkpoint",
            )
            point = json.loads(path.read_bytes())
            text = point["answer"]
            require(
                isinstance(text, str)
                and text == text.strip().lower()
                and str(not text) == row["empty"]
                and all(str(point[f]) == row[f] for f in FIELDS),
                "Input differs from its audited checkpoint",
            )
            answers[key] = text
        flags[str(i)] = "".join(
            "1" if answers[a] == answers[b] else "0" for a, b in PAIRS
        )
    return flags


def joined(first, second, flags):
    require(len(flags) == 100, "Wrong equality record count")
    rows = []
    for i, family, q8_match in sources(first, second):
        bits = flags.get(str(i), "")
        require(
            isinstance(bits, str) and re.fullmatch(r"[01]{15}", bits),
            "Invalid pair flags",
        )
        same = {v: {v} for v in VARIANTS}
        for (a, b), bit in zip(PAIRS, bits, strict=True):
            if bit == "1":
                same[a].add(b)
                same[b].add(a)
        require(str("q8" in same["bf16"]) == q8_match, "Q8 reference changed")
        for v, source in family.items():
            public = {f: source[f] for f in FIELDS}
            public["variant"] = v
            for other in VARIANTS:
                equal = other in same[v]
                require(
                    equal
                    or not any(
                        source[f] == family[other][f] == "True"
                        for f in ("empty", "exact")
                    ),
                    "Two empty or exact answers must match",
                )
                if equal:
                    require(same[other] == same[v], "Non-transitive match")
                    require(
                        all(
                            source[f] == family[other][f]
                            for f in ("empty", "exact", "relaxed")
                        ),
                        "A matching answer received different scores",
                    )
                key = "matches_" + ("q8_0" if other == "q8" else other)
                require(
                    source.get(key, str(equal)) == str(equal),
                    "A published comparison changed",
                )
                public["matches_" + other] = str(equal)
            rows.append(public)
    return rows


def save(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--baseline", type=Path, required=True)
    cli.add_argument("--followup", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    matrix = compare_private(args.baseline, args.followup)
    observations = joined(
        args.baseline / "chartqa.csv", args.followup / "unsloth-chartqa.csv", matrix
    )
    save(args.out, observations)
    print(
        len(observations),
        "observations,",
        len(matrix) * len(PAIRS),
        "answer comparisons",
    )
