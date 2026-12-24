"""Reproduce the examples directly from Parquet, independently of the browser."""

from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
TABLE = ROOT / "data/tensor_layouts.parquet"
SUMMARY = ROOT / "data/gguf-diff-examples.json"
PAIRS = {
    "nano": ("NemoChonk-Nano-95B-A7B-Preview", "UD-Q4_K_XL", "UD-Q8_K_XL"),
    "glimmer": ("Muse-Glimmer-1.5-30B", "UD-IQ4_XS", "UD-Q4_K_XL"),
    "qwen4": ("Qwen4-35B-A3B", "UD-Q4_K_XL", "UD-Q5_K_XL"),
    "deepseek": ("DeepSeek-V4.1-Flash-1214", "UD-Q3_K_XL", "UD-Q4_K_XL"),
}
EXPERT = re.compile(r"blk\.\d+\.ffn_(gate_up|gate|up|down)_exps\.weight")
FIELDS = ("ne0", "ne1", "ne2", "ne3")


def require(ok):
    if not ok:
        raise ValueError("Check pinned GGUF metadata")


def repo(name):
    return "unsloth/" + name + "-GGUF"


def collect():
    wanted = {(repo(model), q) for model, a, b in PAIRS.values() for q in (a, b)}
    deep = repo(PAIRS["deepseek"][0])
    wanted.add((deep, "UD-Q2_K_XL"))
    data = json.loads((ROOT / "docs/catalog.json").read_bytes())
    indexed = {
        (s["repo"], b["quant"]): (s["revision"], b)
        for s in data["sources"]
        for b in s["variants"]
    }
    groups = {key: {} for key in wanted}
    filters = [[("repo_id", "=", r), ("quant", "=", q)] for r, q in sorted(wanted)]
    for batch in pq.read_table(TABLE, filters=filters, use_threads=False).to_batches():
        for row in batch.to_pylist():
            key = row["repo_id"], row["quant"]
            rev, build = indexed[key]
            part = build["files"][row["part"] - 1]
            name = row["tensor_name"]
            require(row["revision"] == rev and row["file_sha256"] == part["sha256"])
            require(
                name not in groups[key]
                and row["file_offset"] + row["tensor_bytes"] <= part["bytes"]
            )
            groups[key][name] = row
    result = {}
    for label, (model, a, b) in PAIRS.items():
        name = repo(model)
        rev, one = indexed[name, a]
        _, two = indexed[name, b]
        before, after = groups[name, a], groups[name, b]
        require(before.keys() == after.keys() and before)
        require(
            one["parameters"]
            == two["parameters"]
            == sum(x["elements"] for x in before.values())
        )
        volumes = collections.Counter()
        transitions = collections.defaultdict(collections.Counter)
        sizes = []
        for build in (one, two):
            sizes.append(sum(x["bytes"] for x in build["files"]))
        effects = []
        for k, r in before.items():
            s = after[k]
            require(all(r[f] == s[f] for f in (*FIELDS, "elements")))
            left, right = r["storage_type"], s["storage_type"]
            delta = s["tensor_bytes"] - r["tensor_bytes"]
            effects.append((abs(delta), k, delta, left, right))
            if left != right:
                volumes["changed_tensors"] += 1
                volumes["changed_values"] += r["elements"]
                volumes["grown_bytes" if delta >= 0 else "shrunk_bytes"] += abs(delta)
            else:
                require(delta == 0)
            transitions[left + " to " + right].update(
                tensors=1, values=r["elements"], change_bytes=delta
            )
        effect = volumes["grown_bytes"] - volumes["shrunk_bytes"]
        _, largest, change, src, dst = max(effects)
        require(effect == sum(x["change_bytes"] for x in transitions.values()))
        result[label] = {
            "repo_id": name,
            "revision": rev,
            "a": a,
            "b": b,
            "file_bytes": sizes,
            "net_change": sizes[1] - sizes[0],
            "tensors": len(before),
            "values": one["parameters"],
            **{
                k: volumes[k]
                for k in (
                    "changed_tensors",
                    "changed_values",
                    "grown_bytes",
                    "shrunk_bytes",
                )
            },
            "header_padding_change": sizes[1] - sizes[0] - effect,
            "largest_absolute_change": {
                "tensor": largest,
                "bytes": change,
                "a": src,
                "b": dst,
            },
            "formats": dict(sorted(transitions.items())),
        }
    matrices = {}
    for (name, q), group in sorted(groups.items()):
        entries = [r for k, r in group.items() if EXPERT.fullmatch(k)]
        if name != deep and name != repo(PAIRS["nano"][0]):
            continue
        types = collections.Counter(r["storage_type"] for r in entries)
        values = collections.Counter()
        for r in entries:
            values[r["storage_type"]] += r["elements"]
        if name == deep:
            require(len(entries) == 120 and sum(values.values()) == 543581798400)
            require(len({x["elements"] for x in entries}) == 1)
        else:
            require(set(values) == {"MXFP4"} and values["MXFP4"] == 90194313216)
        matrices[name + ":" + q] = {
            "matrices": dict(sorted(types.items())),
            "values": dict(sorted(values.items())),
        }
    result["routed_experts"] = matrices
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    report = collect()
    if args.write:
        with SUMMARY.open("x") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
    require(json.loads(SUMMARY.read_bytes()) == report)
    for k in PAIRS:
        r = report[k]
        print(
            k,
            r["changed_values"],
            "of",
            r["values"],
            "values. Bytes added",
            r["grown_bytes"],
            "removed",
            r["shrunk_bytes"],
            "metadata",
            r["header_padding_change"],
            "net",
            r["net_change"],
        )
