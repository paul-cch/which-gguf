"""Verify the software Vulkan expert locations and extract the 55 initial masks."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs/moe/layers"
COMMIT = "cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4"
LIMIT = 128 * 2**20  # maxStorageBufferRange on the reference software device


def require(test, msg):
    if not test:
        raise ValueError(msg)


def verify(table, web):
    builds = {b["repo"] + ":" + b["quant"]: b for b in web["builds"]}
    groups = defaultdict(dict)
    for row in table.to_pylist():
        name = row["repo_id"] + ":" + row["quant"]
        slot = row["n_cpu_moe"], row["kv"], row["context_tokens"]
        require(row["llama_commit"] == COMMIT and row["revision"] == builds[name]["revision"],
                "Unexpected llama.cpp or model revision")
        require(slot not in groups[name], "Repeated plan")
        groups[name][slot] = row
    require(len(builds) == 55 and groups.keys() == builds.keys(), "Missing build")
    masks, counts, moved = {}, Counter(), Counter()
    seen = {(n, kv, 2048 << i) for n in range(41) for kv in ("f16", "q8_0", "q4_0") for i in range(7)}
    for name in sorted(builds):
        group = groups[name]
        require(group.keys() == seen, "Missing plan for " + name)
        first = group[0, "q8_0", 32768]
        mask = masks[name] = first["device_mask"]
        require(len(mask) == 120 and set(mask) <= {"0", "1"}, "Invalid location mask")
        b = builds[name]
        sizes = [b["sizes"][tag] for tag in b["tensors"][:120]]
        for size, bit in zip(sizes, mask, strict=True):
            counts[size, bit] += 1
        moved[mask.count("1")] += 1
        for (n, kv, ctx), row in group.items():
            cut = 3 * n
            after = "0" * cut + mask[cut:]
            delta = sum(size for size, bit in zip(sizes[:cut], mask[:cut]) if bit == "1")
            start = group[0, kv, ctx]
            require(row["device_mask"] == after and row["routed_on_device"] == after.count("1"),
                    "Unexpected change beyond the CPU prefix")
            require(row["requested_expert_bytes"] == sum(sizes[:cut])
                    and row["moved_expert_bytes"] == delta
                    and start["device_model_bytes"] - row["device_model_bytes"] == delta
                    and row["host_model_bytes"] - start["host_model_bytes"] == delta,
                    "Expert sizes disagree with model memory")
            for pool in ("host", "device"):
                fields = sum(row[pool + "_" + f + "_bytes"] for f in ("model", "context", "compute"))
                require(row[pool + "_bytes"] == fields, "Inconsistent total")
    # These are observed associations for a specific driver and model family.
    require(all((size <= LIMIT) == (bit == "1") for size, bit in counts),
            "Recheck the observed device range")
    report = dict(
        on_device=sum(n for (size, bit), n in counts.items() if bit == "1"),
        on_host=sum(n for (size, bit), n in counts.items() if bit == "0"),
        largest_device_mib=max(size for size, bit in counts if bit == "1") // 2**20,
        smallest_host_mib=min(size for size, bit in counts if bit == "0") // 2**20,
        none=moved[0], some=55-moved[120]-moved[0], all=moved[120],
    )
    return dict(commit=COMMIT, masks=masks, report=report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    source = (PAGE / "plans.js").read_text(encoding="utf-8").strip()
    web = json.loads(source.removeprefix("const ExpertData = ").removesuffix(";"))
    table = pq.read_table(ROOT / "data/qwen4_expert_layers.parquet", use_threads=False)
    data = verify(table, web)
    body = "const VulkanLocations = " + json.dumps(data, separators=(",", ":")) + ";\n"
    dest = PAGE / "locations.js"
    if args.write:
        dest.write_text(body, encoding="utf-8")
    require(dest.read_text(encoding="utf-8") == body, "Rebuild locations.js")
    print(table.num_rows, "software Vulkan plans verified", data["report"])


if __name__ == "__main__":
    main()
