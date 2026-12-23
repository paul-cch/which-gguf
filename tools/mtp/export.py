"""Publish joinable MTP tables and de-duplicate identical CPU profiles for the browser."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import itertools
import json
from collections import Counter, defaultdict

import pyarrow as pa
import pyarrow.parquet as pq
from snapshot import BIN, ROOT, require
from verify import read, setting

DATA = ROOT / "data"
WEB = ROOT / "docs/mtp"
CACHE = ("f16", "q8_0", "q4_0")
CONTEXTS = tuple(2**p for p in range(11, 19))
LIMITS = (0, 1, 2, 4, 8)
IDENTITY = ("repo_id", "revision", "quant")
TEXT = {
    *IDENTITY,
    "architecture",
    "first_file",
    "status",
    "route",
    "draft_file",
    "kv_type",
    "path",
    "aliases",
    "sha256",
    "control_quant",
    "template",
}
FLAGS = {
    "has_trunk",
    "projection",
    "embedding_norm",
    "hidden_norm",
    "own_embedding",
    "own_output_norm",
    "own_output",
    "other_projection",
    "shared_kv",
}
BUFFER = (
    "target_context_bytes",
    "target_compute_bytes",
    "draft_context_bytes",
    "draft_compute_bytes",
    "rollback_rows",
)


def convert(row):
    return {
        k: v if k in TEXT else bool(int(v)) if k in FLAGS else int(v)
        for k, v in row.items()
    }


def emit(name, rows):
    require(rows and all(tuple(r) == tuple(rows[0]) for r in rows), "Different columns")
    table = pa.Table.from_pylist(rows)
    require(
        table.num_rows == len(rows) and all(f.null_count == 0 for f in table.columns),
        "Null entries",
    )
    dest = DATA / f"mtp_{name}.parquet"
    pq.write_table(table, dest, compression="zstd")
    require(table.equals(pq.read_table(dest)), "Parquet mismatch")
    # Standard gzip without a machine-specific file name or modification time.
    compressed = name == "plans"
    path = DATA / (f"mtp-{name}.csv" + (".gz" if compressed else ""))
    with path.open("wb") as stream:
        file = (
            gzip.GzipFile(
                fileobj=stream, mode="wb", filename="", mtime=0, compresslevel=6
            )
            if compressed
            else stream
        )
        with io.TextIOWrapper(file, encoding="utf-8", newline="") as text:
            w = csv.DictWriter(text, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    with (gzip.open if compressed else open)(
        path, "rt", encoding="utf-8", newline=""
    ) as stream:
        for record, expect in zip(csv.DictReader(stream), rows, strict=True):
            require(all(record[k] == str(v) for k, v in expect.items()), "CSV mismatch")
    print(dest.name, len(rows), dest.stat().st_size, path.stat().st_size, flush=True)


def key(r):
    return tuple(r[k] for k in IDENTITY)


def normalize(rows, route):
    for raw in rows:
        r = convert(raw)
        yield {
            **{k: r[k] for k in (*IDENTITY, "architecture")},
            "route": route,
            "draft_file": r.get("draft_file", ""),
            **{
                k: r[k]
                for k in (
                    "kv_type",
                    "context_tokens",
                    "draft_max",
                    "rollback_rows",
                    "model_bytes",
                    "target_context_bytes",
                    "target_compute_bytes",
                )
            },
            "draft_model_bytes": r.get("draft_model_bytes", 0),
            "draft_context_bytes": r["draft_context_bytes"],
            "draft_compute_bytes": r["draft_compute_bytes"],
            "shared_kv": r.get("shared_kv", False),
            **{
                k: r[k]
                for k in ("shared_compute_bytes", "total_bytes", "overhead_bytes")
            },
        }


def profile(rows, variant, detail, draft, ref):
    series = {setting(r): r for r in rows}
    keys = list(
        itertools.product(
            CACHE, [n for n in CONTEXTS if n <= variant["context_limit"]], LIMITS
        )
    )
    require(len(keys) == len(rows) and set(series) == set(keys), "Wrong settings")
    extra = (
        series["f16", 2048, 2]["draft_model_bytes"] if draft else detail["block_bytes"]
    )
    require(
        extra > 0 and (not draft or extra <= draft["bytes"]),
        "Missing prediction weights",
    )
    points = []
    for kv, n, limit in keys:
        r = series[kv, n, limit]
        require(
            r["architecture"] == variant["architecture"]
            and r["model_bytes"] == ref + (extra if limit and not draft else 0)
            and r["draft_model_bytes"] == (extra if limit and draft else 0),
            "Model weight mismatch",
        )
        t, c, d, e, rs = (r[k] for k in BUFFER)
        require(
            t > 0 and c > 0 and bool(e) == bool(limit) and rs in (0, limit),
            "Incomplete memory report",
        )
        require(
            r["shared_kv"] == bool(draft and limit and r["architecture"] == "gemma4"),
            "KV sharing",
        )
        require(r["shared_compute_bytes"] == min(c, e), "Compute overlap")
        total = ref + (extra if limit else 0) + t + d + max(c, e)
        require(
            total == r["total_bytes"]
            and total - series[kv, n, 0]["total_bytes"] == r["overhead_bytes"],
            "Browser reconstruction",
        )
        points.append((t, c, d, e, rs))
    return extra, tuple(points)


def compact(index, inventory, drafts, plans):
    # The ordinary CLI includes CPU repacking. The server and WebAssembly
    # inspector disable it. Check the baseline against the independent replay.
    by_build = {
        (r["repo"], r["revision"], r["quant"]): r
        for r in read(DATA / "browser-checks.csv")
        if r["status"] == "ok"
    }
    groups = defaultdict(list)
    for r in plans:
        groups[(*key(r), r["draft_file"])].append(r)
    by_source = defaultdict(list)
    for d in drafts:
        by_source[d["repo_id"], d["revision"]].append(d)
    entries = {key(r): r for r in inventory}
    require(len(entries) == len(inventory), "Duplicate file set")
    tables = {}
    used = set()
    sources = []
    for src in index["sources"]:
        source = {k: src[k] for k in ("repo", "revision", "name", "license")}
        pair = (src["repo"], src["revision"])
        options = by_source.get(pair, [])
        good = [d for d in options if d["status"] == "planned"]
        source["drafts"] = [
            {k: d[k] for k in ("path", "bytes", "sha256", "aliases", "status")}
            for d in options
        ]
        source["builds"] = []
        for v in src["variants"]:
            id3 = (*pair, v["quant"])
            d = entries.pop(id3)
            require(
                d["status"] in ("embedded", "none")
                and d["parts"] == len(v["files"])
                and d["file_bytes"] == sum(p["bytes"] for p in v["files"])
                and v["architecture"] == d["architecture"],
                "Inventory mismatch",
            )
            embedded = d["status"] == "embedded"
            choice = [None] if embedded else good
            route = "embedded" if embedded else "separate" if choice else "unconfirmed"
            d["route"] = route
            d["separate_options"] = len(good) if not embedded else 0
            check = by_build[id3]
            require(
                int(check["linux_model_bytes"]) == v["model_bytes"],
                "CLI weight mismatch",
            )
            model = int(check["wasm_model_bytes"])
            repack = v["model_bytes"] - model
            require(
                model > 0 and repack == int(check["linux_minus_wasm_bytes"]) >= 0,
                "Repacking mismatch",
            )
            build = {
                "quant": v["quant"],
                "architecture": v["architecture"],
                "route": route,
                "layer": d["layers"],
                "tensors": d["block_tensors"],
                "bytes": d["file_bytes"],
                "limit": min(v["context_limit"], max(CONTEXTS)),
                "model": model,
                "cli_repack": repack,
                "files": v["files"],
                "plans": [],
            }
            for opt in choice:
                path = opt["path"] if opt else ""
                id4 = (*id3, path)
                rows = groups.pop(id4)
                # Compare the baseline with the independently sized text picker.
                # Output limits and weight repacking differ. KV state must agree.
                baseline = index["profiles"][v["profile"]]
                for r in rows:
                    if r["draft_max"] == 0:
                        state = baseline[r["kv_type"]][str(r["context_tokens"])][0]
                        require(
                            r["target_context_bytes"] == state,
                            f"Server context differs from text picker for {id4}",
                        )
                extra, points = profile(rows, v, d, opt, model)
                profile_id = tables.setdefault(points, len(tables))
                build["plans"].append(
                    {"path": path, "weights": extra, "profile": profile_id}
                )
                if path:
                    used.add((*pair, path))
            source["builds"].append(build)
        sources.append(source)
    require(
        not groups
        and not entries
        and used
        == {
            (d["repo_id"], d["revision"], d["path"])
            for d in drafts
            if d["status"] == "planned"
        },
        "Incomplete join",
    )
    return {
        "schema": 1,
        "catalog_sha256": hashlib.sha256(
            (ROOT / "docs/catalog.json").read_bytes()
        ).hexdigest(),
        "snapshot": index["snapshot"],
        "llama_cpp": index["llama_cpp"],
        "caches": CACHE,
        "contexts": CONTEXTS,
        "limits": LIMITS,
        "sources": sources,
        "profiles": list(tables),
        "counts": {
            "builds": len(inventory),
            "plans": len(plans),
            **dict(Counter(d["route"] for d in inventory)),
            "drafts": len(used),
            "pairings": sum(d["separate_options"] for d in inventory),
        },
    }


def main():
    index = json.loads((ROOT / "docs/catalog.json").read_bytes())
    inventory = [convert(r) for r in read(BIN / "inventory.csv")]
    drafts = [convert(r) for r in read(BIN / "controls.csv")]
    plans = list(normalize(read(BIN / "plans.csv"), "embedded"))
    require(len(plans) == 20280, "Embedded plans incomplete")
    plans.extend(normalize(read(BIN / "separate.csv"), "separate"))
    require(len(inventory) == 2185 and len(drafts) == 77, "Changed source list")
    result = compact(index, inventory, drafts, plans)
    require(
        result["counts"]["embedded"] == 169 and result["counts"]["separate"] == 199,
        "Coverage changed",
    )
    for name, rows in [("builds", inventory), ("drafts", drafts), ("plans", plans)]:
        emit(name, rows)
    WEB.mkdir(exist_ok=True)
    file = WEB / "plans.json"
    file.write_text(
        json.dumps(result, separators=(",", ":"), ensure_ascii=False) + "\n"
    )
    print(
        result["counts"],
        len(result["profiles"]),
        "unique tables",
        file.stat().st_size,
        "bytes",
    )


if __name__ == "__main__":
    main()
