"""Publish mixed CPU plans only when every template matches its catalog entry."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / "docs/catalog.json"
INDEX = ROOT / "docs/kv-cache/memory.json"
DATA = ROOT / "data"
TABLE = DATA / "cache_mixed_plans.parquet"
KEYS = ("f16", "q8_0", "q4_0")
PAIRS = tuple(":".join(t) for t in itertools.permutations(KEYS, 2))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources(catalog):
    return {
        (s["repo"], s["revision"], b["quant"]): (s, b)
        for s in catalog["sources"]
        for b in s["variants"]
    }


def compact(catalog, replay):
    proof = replay["inputs"]
    require(
        proof["catalog"] == sha(CATALOG)
        and proof["runtime"] == catalog["llama_cpp"]
        and proof["archive"] == sha(DATA / "gguf-templates.tar.xz")
        and proof["checker"] == sha(Path(__file__).with_name("plan_grid.py")),
        "Native replay has different inputs",
    )
    entries = sources(catalog)
    families = {}
    count = unsupported = 0
    for record in replay["records"]:
        _, b = entries.pop(tuple(record["model"]))
        p = b["profile"]
        mixed = record["plans"]
        require(
            families.setdefault(p, mixed) == mixed,
            "This profile needs separate mixed allocations",
        )
        count += sum(map(len, mixed.values()))
        unsupported += not mixed
    require(
        not entries and set(families) == set(range(len(catalog["profiles"]))),
        "Unpaired native results",
    )
    require(
        (count, unsupported) == (replay["count"], replay["unsupported"]),
        "Native totals disagree",
    )
    return dict(
        catalog_sha256=proof["catalog"],
        template_sha256=proof["archive"],
        llama_cpp=proof["runtime"],
        snapshot=catalog["snapshot"],
        builds=len(replay["records"]) - unsupported,
        matched_only=unsupported,
        plans=count,
        profiles=[families[i] for i in range(len(families))],
    )


def validate(catalog, extra):
    require(
        extra["catalog_sha256"] == sha(CATALOG)
        and extra["snapshot"] == catalog["snapshot"]
        and extra["llama_cpp"] == catalog["llama_cpp"]
        and extra["template_sha256"] == sha(DATA / "gguf-templates.tar.xz"),
        "Snapshot mismatch",
    )
    for base, mix in zip(catalog["profiles"], extra["profiles"], strict=True):
        if not mix:
            continue
        require(set(mix) == set(PAIRS), "Missing key or value format")
        for table in mix.values():
            require(set(table) == set(base["f16"]), "Different context coverage")
            for size in table.values():
                require(
                    len(size) == 2 and all(type(n) is int and n > 0 for n in size),
                    "Invalid allocation",
                )


def verify_loaded(catalog, extra):
    entries = sources(catalog)
    seen = set()
    with (DATA / "mixed-loaded.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            tag = (r["repo_id"], r["revision"], r["quant"])
            _, b = entries[tag]
            ctx = r["context_tokens"]
            k, v = r["key_type"], r["value_type"]
            require(
                r["file_sha256"] == b["files"][0]["sha256"]
                and ctx == "2048"
                and len(b["files"]) == 1,
                "Loaded test file changed",
            )
            spec = (tag, k, v)
            require(spec not in seen, "Duplicate loaded case")
            seen.add(spec)
            p = b["profile"]
            state, compute = (
                catalog["profiles"][p][k]
                if k == v
                else extra["profiles"][p][k + ":" + v]
            )[ctx]
            actual = [
                int(r[x + "_bytes"])
                for x in ("model", "repacked", "context", "compute")
            ]
            require(
                actual == [b["model_bytes"], b["repacked_bytes"], state, compute],
                "Full file differs from plan",
            )
    require(
        len(seen) == 18
        and len({tag for tag, _, _ in seen}) == 6
        and {(k, v) for _, k, v in seen}
        == {("f16", "f16"), ("q4_0", "q8_0"), ("q8_0", "q4_0")},
        "Incomplete controls",
    )


def plans(catalog, extra):
    for (repo, rev, quant), (s, b) in sources(catalog).items():
        profile = extra["profiles"][b["profile"]]
        if not profile:
            continue
        files = b["files"]
        disk = sum(f["bytes"] for f in files)
        for key in PAIRS:
            k, v = key.split(":")
            for n in sorted(profile[key], key=int):
                state, compute = profile[key][n]
                yield dict(
                    model=s["name"],
                    repo_id=repo,
                    revision=rev,
                    quant=quant,
                    filename=files[0]["path"],
                    shard_count=len(files),
                    file_bytes=disk,
                    architecture=b["architecture"],
                    context_tokens=int(n),
                    key_type=k,
                    value_type=v,
                    model_bytes=b["model_bytes"],
                    context_bytes=state,
                    compute_bytes=compute,
                    total_bytes=b["model_bytes"] + state + compute,
                )


def summary(catalog, extra):
    totals = Counter()
    for _, b in sources(catalog).values():
        profile = extra["profiles"][b["profile"]]
        if not profile:
            totals["matched only"] += 1
            continue
        totals["builds"] += 1
        totals["plans"] += sum(map(len, profile.values()))
        a, both = profile["q8_0:q4_0"], profile["q4_0:q8_0"]
        if a != both:
            totals["unequal"] += 1
        for n in a:
            totals["contexts"] += 1
            if a[n] != both[n]:
                totals["unequal contexts"] += 1
    require(
        extra["plans"] == totals["plans"]
        and extra["matched_only"] == totals["matched only"]
        and extra["builds"] == totals["builds"]
        and totals["builds"] + totals["matched only"] == catalog["counts"]["builds"],
        "Wrong coverage",
    )
    return dict(totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--native", type=Path, help="Complete plans.json from plan_grid.py"
    )
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.write and not args.native:
        parser.error("--write requires --native")
    import pyarrow as pa
    import pyarrow.parquet as pq

    catalog = json.loads(CATALOG.read_bytes())
    extra = (
        compact(catalog, json.loads(args.native.read_bytes()))
        if args.native
        else json.loads(INDEX.read_bytes())
    )
    validate(catalog, extra)
    verify_loaded(catalog, extra)
    print(summary(catalog, extra), flush=True)
    table = pa.Table.from_pylist(list(plans(catalog, extra)))
    require(table.num_rows == extra["plans"], "Wrong number of rows")
    if args.write:
        INDEX.write_text(
            json.dumps(extra, separators=(",", ":"), sort_keys=True) + "\n"
        )
        pq.write_table(table, TABLE, compression="zstd")
    require(
        json.loads(INDEX.read_bytes()) == extra and pq.read_table(TABLE).equals(table),
        "Export differs",
    )
    print("Compared every row and all 18 loaded controls")


if __name__ == "__main__":
    main()
