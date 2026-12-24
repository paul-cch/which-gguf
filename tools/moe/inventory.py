"""List builds with routed expert tensors in the published GGUF catalog."""

import argparse
import csv
import json
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
# LLM_FFN_EXPS_REGEX in llama.cpp b13638 common/common.h
EXPERTS = r"\.ffn_(up|down|gate|gate_up)_(ch|)exps"


def inventory(catalog, layouts):
    revisions = {
        (s["repo"], v["quant"]): s["revision"]
        for s in catalog["sources"] for v in s["variants"]
    }
    fields = ["repo_id", "quant", "revision", "tensor_name", "tensor_bytes"]
    records = {}
    for batch in pq.ParquetFile(layouts).iter_batches(25000, columns=fields, use_threads=False):
        selected = batch.filter(pc.match_substring_regex(batch.column("tensor_name"), EXPERTS))
        for t in selected.to_pylist():
            key = t["repo_id"], t["quant"]
            if revisions.get(key) != t["revision"]:
                raise ValueError(f"Check the catalog revision for {key}")
            totals = records.setdefault(key, {"bytes": 0, "tensors": 0, "blocks": set()})
            totals["bytes"] += t["tensor_bytes"]
            totals["tensors"] += 1
            totals["blocks"].add(int(t["tensor_name"].split(".")[1]))
    for (repo, quant), data in sorted(records.items()):
        yield repo, quant, data["bytes"], data["tensors"], len(data["blocks"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "data/moe-builds.csv")
    args = parser.parse_args()
    catalog = json.loads((ROOT / "docs/catalog.json").read_text())
    rows = list(inventory(catalog, ROOT / "data/tensor_layouts.parquet"))
    if not rows:
        raise ValueError("No matching tensors")
    with args.out.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["repo", "quant", "expert_bytes", "tensors", "physical_blocks"])
        writer.writerows(rows)
    print(f"{len(rows)} builds from {len({row[0] for row in rows})} repositories")


if __name__ == "__main__":
    main()
