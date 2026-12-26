"""Reconstruct paired cache choices. Leave unobserved verdicts null."""

import argparse
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from choices_page import DATA, require, samples

KEYS = ("f16", "q8_0", "q4_0")
MIXED = ("f16", "q8_0:q4_0", "q4_0:q8_0")
UNIFORM_EDGES = ("q8_vs_f16", "q4_vs_f16", "q4_vs_q8")
MIXED_EDGES = ("q8k_q4v_vs_f16", "q4k_q8v_vs_f16", "q4k_q8v_vs_q8k_q4v")
PAIRS = ((0, 1), (0, 2), (1, 2))
OUT = DATA / "kv_choices.parquet"
MIXED_OUT = DATA / "kv_choices_mixed.parquet"


def expand(group, indices, keys=KEYS):
    """For a binary task, every gain fixes both the old and new verdicts."""
    require(len(group) == 4, "Expected F16 and three paired comparisons")
    scores = [item["correct"] for item in group[:3]]
    require(
        [r["cache"] for r in group[:3]] == list(keys)
        and group[0]["reference"] == keys[0]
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
            and item["cache"] == keys[b]
            and item["reference"] == keys[a]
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


def serial_control(report, patterns):
    """The first 24 checks compare a single sequence with the main F16 batches."""
    trial = report["serial_f16"]
    up, down = trial["gained"], trial["lost"]
    require(
        trial["items"] == 24
        and len(set(up + down)) == len(up) + len(down) == trial["changed"]
        and set(up + down).issubset(range(24)),
        "Check serial control rows",
    )
    changes = {i: "gained" for i in up} | {i: "lost" for i in down}
    baseline = trial["correct"] - len(up) + len(down)
    known = []
    for i in range(24):
        pattern = patterns[i]
        if i in changes:
            original = int(changes[i] == "lost")
            require(
                pattern is None or pattern[0] == original, "Conflicting F16 verdict"
            )
            known.append(original)
        elif pattern is not None:
            known.append(pattern[0])
    require(
        sum(known) <= baseline <= sum(known) + 24 - len(known),
        "Invalid serial score",
    )
    return changes


def file_rows(entry):
    doc = entry["report"]
    mixed = doc["schema"] == 2
    keys = MIXED if mixed else KEYS
    names = ("f16", "q8k_q4v", "q4k_q8v") if mixed else KEYS
    edges = MIXED_EDGES if mixed else UNIFORM_EDGES
    n = doc["counts"]["items"]
    require(n == 1267 and len(doc["blocks"]) == 6, "Expected six complete groups")
    patterns = expand(doc["overall"], range(n), keys)
    serial = serial_control(doc, patterns)
    if doc["threads"] == 2:
        require(
            not serial and not any(row["ties"] for row in doc["overall"]),
            "Unexpected control change or tie on a small model",
        )
    if mixed:
        require(set(doc["kv_mib"]) == set(keys), "Wrong KV buffer types")
        buffers = [round(sum(doc["kv_mib"][k]), 2) for k in keys]
        require(
            all(0 < size < buffers[0] for size in buffers[1:]),
            "Check reported KV sizes",
        )
    for j in range(3):
        require(
            sum(group[j]["correct"] for group in doc["blocks"])
            == doc["overall"][j]["correct"],
            "Unexpected group totals",
        )
    for k, block in enumerate(doc["blocks"]):
        for i, pattern in expand(block, range(k, n, 6), keys).items():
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
        if mixed:
            row["cohort"] = "small" if doc["threads"] == 2 else "large"
            row["threads"] = doc["threads"]
            row["serial_f16_vs_batch"] = serial.get(i, "same") if i < 24 else None
            if pattern is None and i in serial:
                # The serial change identifies batched F16. All three agreed in batch.
                pattern = (int(serial[i] == "lost"),) * 3
        for (a, b), key in zip(PAIRS, edges, strict=True):
            diff = (pattern[b] - pattern[a]) if pattern is not None else 0
            row[key] = {0: "same", 1: "gained", -1: "lost"}[diff]
        for j, key in enumerate(names):
            row[key + "_correct"] = bool(pattern[j]) if pattern is not None else None
            if mixed:
                row[key + "_mib"] = buffers[j]
                row[key + "_tie"] = i in doc["overall"][j]["ties"]
        if mixed:
            row["weight_hashes"] = doc["model_sha256"]
        else:
            row["model_sha256"] = doc["model_sha256"][0]
        row["report_sha256"] = entry["digest"]
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    full = [e for e in samples() if e["report"]["mode"] == "full"]
    for schema, target in ((1, OUT), (2, MIXED_OUT)):
        selected = [
            e
            for e in full
            if e["report"]["schema"] == schema
            and (schema == 2 or e["report"]["threads"] == 2)
        ]
        require(len(selected) == (14 if schema == 2 else 12), "Check the study cohorts")
        rows = [row for entry in selected for row in file_rows(entry)]
        table = pa.Table.from_pylist(rows)
        if args.write:
            pq.write_table(table, target, compression="zstd", row_group_size=1267)
        require(table.equals(pq.read_table(target)), f"Stale table {target.name}")
        known = sum(x["f16_correct"] is not None for x in rows)
        print(
            f"{target.name}: {len(selected)} builds, {table.num_rows:,} rows, "
            f"{known:,} known verdicts per cache"
        )


if __name__ == "__main__":
    main()
