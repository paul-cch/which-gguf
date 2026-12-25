"""Reconstruct paired choices for the small GGUFs. Leave unobserved verdicts null."""

import argparse
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from choices_page import DATA, require, samples

KEYS = ("f16", "q8_0", "q4_0")
PAIRS = ((0, 1), (0, 2), (1, 2))
OUT = DATA / "kv_choices.parquet"


def expand(group, indices):
    """For a binary task, every gain fixes both the old and new verdicts."""
    require(len(group) == 4, "Expected F16 and three paired comparisons")
    scores = [item["correct"] for item in group[:3]]
    require(
        [r["cache"] for r in group[:3]] == list(KEYS)
        and group[0]["reference"] == KEYS[0]
        and group[0]["changed"] == 0
        and not group[0]["lost"]
        and not group[0]["gained"]
        and group[0]["items"] == len(indices),
        "Wrong F16 control or cache order",
    )
    edges = {}
    for (a, b), item in zip(PAIRS, group[1:], strict=True):
        plus, minus = item["gained"], item["lost"]
        require(
            item["items"] == len(indices)
            and item["cache"] == KEYS[b]
            and item["reference"] == KEYS[a]
            and item["correct"] == scores[b]
            and item["changed"] == len(plus) + len(minus) == len(set(plus + minus))
            and set(plus + minus).issubset(indices)
            and scores[b] - scores[a] == len(plus) - len(minus),
            "Inconsistent choice totals",
        )
        edges[a, b] = dict.fromkeys(plus, 1) | dict.fromkeys(minus, -1)

    patterns = {}
    for i in indices:
        q8, q4, pair = (edges[p].get(i, 0) for p in PAIRS)
        require(pair == q4 - q8, "Inconsistent directions on an individual question")
        if not (q8 or q4):
            patterns[i] = None
            continue
        base = int((q8 or q4) < 0)
        patterns[i] = (base, base + q8, base + q4)

    known = [row for row in patterns.values() if row is not None]
    unknown = {score - sum(row[j] for row in known) for j, score in enumerate(scores)}
    require(
        len(unknown) == 1 and 0 <= next(iter(unknown)) <= len(indices) - len(known),
        "Score incompatible with changes",
    )
    return patterns


def file_rows(entry):
    doc = entry["report"]
    n = doc["counts"]["items"]
    require(n == 1267 and len(doc["blocks"]) == 6, "Expected six complete groups")
    require(
        all(
            not row["ties"]
            for group in [doc["overall"], *doc["blocks"]]
            for row in group
        )
        and doc["serial_f16"]["items"] == 24
        and not doc["serial_f16"]["changed"],
        "These twelve runs have no main ties or changes in the 24-question control",
    )
    patterns = expand(doc["overall"], range(n))
    for j in range(3):
        require(
            sum(group[j]["correct"] for group in doc["blocks"])
            == doc["overall"][j]["correct"],
            "Unexpected group totals",
        )
    for k, block in enumerate(doc["blocks"]):
        for i, pattern in expand(block, range(k, n, 6)).items():
            require(patterns[i] == pattern, "Group and overall results do not agree")

    for i, pattern in patterns.items():
        row = {
            "file_id": entry["id"],
            "model": entry["name"],
            "weight": entry["quant"],
            "row_id": i,
            "group_id": i % 6,
            "changed_any": pattern is not None,
        }
        for (a, b), key in zip(
            PAIRS, ("q8_vs_f16", "q4_vs_f16", "q4_vs_q8"), strict=True
        ):
            diff = (pattern[b] - pattern[a]) if pattern is not None else 0
            row[key] = {0: "same", 1: "gained", -1: "lost"}[diff]
        for j, key in enumerate(KEYS):
            row[key + "_correct"] = bool(pattern[j]) if pattern is not None else None
        row.update(model_sha256=doc["model_sha256"][0], report_sha256=entry["digest"])
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    small = [
        e
        for e in samples()
        if e["id"] != "qwen4"
        and e["report"]["mode"] == "full"
        and e["report"]["schema"] == 1
    ]
    require(len(small) == 12, "Expected two files for each of six small models")
    rows = [row for entry in small for row in file_rows(entry)]
    table = pa.Table.from_pylist(rows)
    if args.write:
        pq.write_table(table, OUT, compression="zstd", row_group_size=1267)
    require(table.equals(pq.read_table(OUT)), "Stale Parquet table")
    print(
        f"{len(small)} builds, {table.num_rows:,} rows, {sum(x['changed_any'] for x in rows):,} known verdicts per cache"
    )


if __name__ == "__main__":
    main()
