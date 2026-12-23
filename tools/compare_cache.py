"""Compare two memory-saving changes on a fixed cohort of GGUF pairs."""

import csv
import json
from collections import Counter
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "cache-vs-weights"
CONTEXTS = tuple(2048 << i for i in range(7))
BASE, LIGHT = "Q4_K_M", "Q3_K_M"
SCENARIOS = [(BASE, "f16"), (BASE, "q8_0"), (LIGHT, "f16")]


def cohort(data):
    """Choose one complete same-repository pair per model in snapshot popularity order."""
    result = {}
    seen = set()
    for source in sorted(data["sources"], key=lambda s: -s["downloads"]):
        name = source["name"]
        if name in result:
            continue
        builds = {b["quant"]: b for b in source["variants"]}
        if not {BASE, LIGHT}.issubset(builds):
            continue
        if not all(
            str(ctx) in data["profiles"][builds[q]["profile"]].get(kv, {})
            for q, kv in SCENARIOS
            for ctx in CONTEXTS
        ):
            continue
        identity = tuple(tuple(f["sha256"] for f in builds[q]["files"]) for q in (BASE, LIGHT))
        if identity in seen:
            continue
        seen.add(identity)
        rows = []
        for ctx in CONTEXTS:
            totals = []
            for q, kv in SCENARIOS:
                b = builds[q]
                pair = data["profiles"][b["profile"]][kv][str(ctx)]
                totals.append(b["model_bytes"] + sum(pair))
            rows.append(totals)
        result[name] = dict(
            name=name, repo=source["repo"], revision=source["revision"], totals=rows
        )
    return list(result.values())


def export():
    data = json.loads((ROOT / "docs/catalog.json").read_text())
    rows = cohort(data)
    if not rows:
        raise ValueError("No complete pairs")
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "pairs.json").write_text(
        json.dumps(
            {"snapshot": data["snapshot"], "contexts": CONTEXTS, "rows": rows},
            separators=(",", ":"),
        )
        + "\n"
    )
    print("Pairs", len(rows), "by publisher", Counter(r["repo"].split("/")[0] for r in rows))
    with (OUT / "pairs.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            [
                "model",
                "repo",
                "revision",
                "context_tokens",
                "q4_f16_bytes",
                "q4_q8_bytes",
                "q3_f16_bytes",
                "cache_saves_bytes",
                "weights_save_bytes",
            ]
        )
        for i, ctx in enumerate(CONTEXTS):
            savings = []
            for r in rows:
                base, cache, weights = r["totals"][i]
                savings.append((base - cache, base - weights))
                writer.writerow(
                    [r["name"], r["repo"], r["revision"], ctx, base, cache, weights, *savings[-1]]
                )
            print(
                ctx,
                "cache saves more",
                sum(c > w for c, w in savings),
                "ties",
                sum(c == w for c, w in savings),
                "median savings (GiB)",
                [round(median(series) / 2**30, 3) for series in zip(*savings)],
            )


if __name__ == "__main__":
    export()
