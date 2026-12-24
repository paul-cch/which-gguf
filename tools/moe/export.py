"""Check the per-template measurements, then package the browser and CLI data."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import cli_check
import measure as m

BUILD = "cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4"
ROW_NAMES = (
    "context_tokens", "requested_mib", "device_model_bytes", "device_context_bytes",
    "device_compute_bytes", "host_model_bytes", "host_context_bytes", "host_compute_bytes",
    "borrow_bytes", "partial_warning", "disabled_warning",
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_plan(data, specs, routed):
    model = data.get("model")
    if model is not None:
        layers, limit, experts, lazy = model
        if (layers, limit, lazy) != specs or experts < 2:
            raise ValueError(f"Unexpected model shape {model} for {specs}")
    elif data["rows"] or not data.get("error"):
        raise ValueError("Missing model shape")
    ordered = [(n, cap) for n in m.CONTEXTS if n <= specs[1] for cap in m.sizes(routed)]
    actual = []
    for row in data["rows"]:
        if (len(row) != len(ROW_NAMES) or any(type(n) is not int or n < 0 or n > 2**44 for n in row)
                or min(row[2], row[4], row[5]) == 0 or row[9] > 1 or row[10] > 1):
            raise ValueError("Unexpected split")
        if row[8]:
            raise ValueError("Review borrowing before reporting independent device allocations")
        actual.append(tuple(row[:2]))
    if (actual != sorted(set(actual)) or not set(actual).issubset(ordered)
            or (not data.get("error") and len(ordered) != len(actual) + data.get("skipped", 0))):
        raise ValueError("Incomplete or unexpected sequence")
    return len(ordered) - len(actual)


def inventory():
    catalog = json.loads((m.ROOT / "docs/catalog.json").read_text())
    with (m.ROOT / "data/moe-builds.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    counts = {m.key(v): v for v in rows}
    wanted = {k: int(v["expert_bytes"]) for k, v in counts.items()}
    templates, _ = m.templates(wanted)
    groups = {}
    sources = []
    indexes = {}
    for source in sorted(catalog["sources"], key=lambda s: (s["name"].lower(), s["repo"])):
        builds = []
        for build in source["variants"]:
            key = source["repo"] + ":" + build["quant"]
            if key not in wanted:
                continue
            item = templates[key]
            if (source["revision"] != item["revision"] or build["context_limit"] != item["limit"]
                    or build["files"] != [{k: p[k] for k in ("path", "bytes", "sha256")} for p in item["parts"]]):
                raise ValueError(f"Check file revision and geometry for {key}")
            routed = wanted[key]
            gid = m.group_id(item, routed)
            specs = (build["layers"], build["context_limit"], build["lazy_bytes"])
            number, ref, prev = groups.setdefault(gid, (len(groups), specs, routed))
            if ref != specs or m.sizes(prev) != m.sizes(routed):
                raise ValueError("Ambiguous shared sizing input")
            indexes[key] = number
            builds.append({
                "quant": build["quant"], "group": number, "arch": build["architecture"],
                "files": build["files"], "bytes": sum(f["bytes"] for f in build["files"]),
                "routed": routed, "blocks": int(counts[key]["physical_blocks"]),
                "tensors": int(counts[key]["tensors"]),
            })
        if builds:
            entry = {k: source[k] for k in ("name", "repo", "revision", "license")}
            sources.append({**entry, "builds": builds})
    if len(indexes) != len(rows) or set(wanted) != set(indexes):
        raise ValueError("Check coverage and unique build IDs")
    return catalog, sources, groups, indexes, wanted


def load(directory, groups):
    entries = []
    totals = Counter()
    for gid, (number, specs, routed) in groups.items():
        if number != len(entries):
            raise ValueError("Invalid group order")
        record = {"id": gid, "layers": specs[0], "limit": specs[1], "lazy": specs[2], "kv": {}}
        for kv in m.TYPES:
            data = json.loads((directory / f"{gid}-{kv}.json").read_bytes())
            missing = verify_plan(data, specs, routed)
            if "model" in data and record.setdefault("experts", data["model"][2]) != data["model"][2]:
                raise ValueError("Inconsistent expert count")
            record["kv"][kv] = {k: data[k] for k in ("rows", "error", "skipped") if k in data}
            totals["unavailable"] += missing
            totals["blocked"] += int(bool(data.get("error")))
            totals["plans"] += len(data["rows"])
            totals["partial"] += sum(row[9] for row in data["rows"])
            totals["disabled"] += sum(row[10] for row in data["rows"])
        entries.append(record)
    return entries, totals


def cli_fields(row):
    # The CLI truncates each component and each total independently.
    return [v // m.MIB for start in (2, 5)
            for v in (*row[start:start+3], sum(row[start:start+3]))]


def compare(directory, wanted, catalog, indexes, entries):
    checked = []
    for case in cli_check.witnesses(wanted, catalog):
        stored = json.loads((directory / cli_check.filename(case)).read_bytes())
        key, kv, ctx, size = case
        if stored["case"] != list(case) or "mib" not in stored or stored["device"] != "Vulkan0":
            raise ValueError(f"Review CLI output for {case}")
        rows = entries[indexes[key]]["kv"][kv]["rows"]
        row, = [r for r in rows if r[:2] == [ctx, size]]
        expected = cli_fields(row)
        if stored["mib"] != expected:
            raise ValueError(f"Unequal MiB fields for {case}: {expected} vs {stored['mib']}")
        checked.append([*key.split(":"), kv, ctx, size, *expected])
    return checked


def check_header(indexes, entries):
    example = entries[indexes[cli_check.INKLING]]
    ref = json.loads((m.ROOT / "data/inkling-moe-check.json").read_text())
    for test in ref["runs"]:
        row, = [r for r in example["kv"][test["kv"]]["rows"] if r[:2] == [32768, test["mib"]]]
        if row[2:8] != test["bytes"]:
            raise ValueError("Inkling header comparison failed")
    return len(ref["runs"])


def pack(output, sources, entries, metadata):
    obj = {
        "schema": "which-gguf-moe/1", "llama": BUILD, "contexts": m.CONTEXTS, "kv": m.TYPES,
        "requests": m.BUDGETS, "columns": ROW_NAMES, "counts": dict(metadata),
        "sources": sources, "groups": entries,
    }
    encoded = json.dumps(obj, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as file:
        with gzip.GzipFile(filename="", mode="wb", fileobj=file, mtime=0, compresslevel=9) as gz:
            gz.write(encoded)
    print("JSON bytes", len(encoded), "archive bytes", output.stat().st_size, sha(output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--cli", type=Path, required=True)
    args = parser.parse_args()
    catalog, sources, groups, indexes, wanted = inventory()
    entries, counts = load(args.runs, groups)
    checked = compare(args.cli, wanted, catalog, indexes, entries)
    mapped = Counter(indexes.values())
    counts.update({
        "builds": len(wanted), "models": len({s["name"] for s in sources}),
        "repos": len(sources), "groups": len(groups), "cli": len(checked),
        "headers": check_header(indexes, entries),
        "rows": sum(mapped[i] * len(s["rows"]) for i, g in enumerate(entries) for s in g["kv"].values()),
    })
    print(json.dumps(counts, indent=2))
    with (m.ROOT / "data/moe-cli.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["repo", "quant", "kv", "context_tokens", "requested_mib"] +
                        [f"{d}_{v}_mib" for d in ("device", "host")
                         for v in ("model", "context", "compute", "total")])
        writer.writerows(checked)
    pack(m.ROOT / "docs/moe/plans.json.gz", sources, entries, counts)


if __name__ == "__main__":
    main()
