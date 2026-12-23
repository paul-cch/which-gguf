"""Write a typed, one-row-per-plan dataset and its compact browser index."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter

import pyarrow as pa
import pyarrow.parquet as pq
from collect import ROOT, WORK, jobs

DATE = "2026-12-23"
ENGINE = re.search(r"^rev=(\w+)$", (ROOT / "tools/build-planner.sh").read_text(), re.M)[1]
GIB = 1024**3


def display_name(repo):
    name = repo.split("/")[1].removesuffix("-GGUF")
    name = re.sub(r"^(Qwen_|google_|Meta-)", "", name)
    name = re.sub(r"^gemma-(\d+)-12b", r"gemma-\1-12B", name)
    return name.replace("-QAT", "-qat")


def build_catalog(items, *, partial=False):
    catalog = dict(schema=1, snapshot=DATE, llama_cpp=ENGINE, sources=[], profiles=[])
    rows, missing, profile_ids, buckets = [], [], {}, {}
    for source, variant in items:
        repo = source["repo"]
        quant, files = variant["quant"], variant["files"]
        key = "|".join(f["sha256"] for f in files)
        path = WORK / "plans" / (hashlib.sha256(key.encode()).hexdigest() + ".json")
        if not path.exists():
            missing.append(f"{repo}\t{quant}")
            continue
        data = json.loads(path.read_text())
        plans = data.pop("plans")
        model_sizes = {(model, repack) for _, _, model, _, _, repack in plans}
        if len(model_sizes) != 1:
            raise ValueError(f"{repo} {quant} has inconsistent model buffers")
        model, repack = model_sizes.pop()
        disk = sum(f["bytes"] for f in files)
        if not (0 <= data["lazy_bytes"] <= model and model > 0):
            raise ValueError(f"{repo} {quant} invalid lazy memory")
        name = display_name(repo)
        record = buckets.setdefault(repo, {**source, "name": name, "variants": []})
        if "downloads" in source:
            record["downloads"] = int(source["downloads"])
        profile = {}
        for cache, ctx, _, state, work, _ in plans:
            profile.setdefault(cache, {})[ctx] = [state, work]
            total = model + state + work
            rows.append(
                dict(
                    model=name,
                    quant=quant,
                    context_tokens=ctx,
                    kv_type=cache,
                    total_gib=round(total / GIB, 4),
                    total_bytes=total,
                    model_bytes=model,
                    context_bytes=state,
                    compute_bytes=work,
                    file_bytes=disk,
                    shard_count=len(files),
                    repo_id=repo,
                    filename=files[0]["path"],
                    revision=source["revision"],
                    base_model=source.get("base_model") or None,
                    license_tag=source.get("license") or None,
                    architecture=data["architecture"],
                    parameter_count=data["parameters"],
                    layer_count=data["layers"],
                    context_limit=data["context_limit"],
                    lazy_bytes=data["lazy_bytes"],
                    repacked_bytes=repack,
                    files=files,
                    backend="CPU",
                    n_batch=512,
                    n_ubatch=128,
                    n_seq_max=1,
                    flash_attention=True,
                    swa_full=False,
                    llama_cpp=ENGINE,
                    snapshot=DATE,
                )
            )
        # Many quantizations share context and compute allocations byte for byte.
        # Deduplicate only after each distinct set of GGUF blobs has run.
        signature = json.dumps(profile, sort_keys=True)
        if signature not in profile_ids:
            profile_ids[signature] = len(catalog["profiles"])
            catalog["profiles"].append(profile)
        record["variants"].append(
            {
                **variant,
                **data,
                "model_bytes": model,
                "repacked_bytes": repack,
                "profile": profile_ids[signature],
            }
        )
    for source in buckets.values():
        source["variants"].sort(key=lambda v: sum(f["bytes"] for f in v["files"]))
        catalog["sources"].append(source)
    if not rows:
        raise SystemExit("No completed profiles")
    catalog["counts"] = dict(
        plans=len(rows),
        builds=sum(len(s["variants"]) for s in buckets.values()),
        repositories=len(buckets),
        models=len(set(s["name"] for s in buckets.values())),
        quantizations=len(set(row["quant"] for row in rows)),
        split_builds=sum(len(v["files"]) > 1 for s in buckets.values() for v in s["variants"]),
    )
    print(
        catalog["counts"],
        "missing",
        len(missing),
        "cache rows",
        Counter(r["kv_type"] for r in rows),
    )
    if missing and not partial:
        (WORK / "missing.tsv").write_text("\n".join(missing) + "\n")
        raise SystemExit("Unplanned builds. Inspect WORKDIR/missing.tsv before publishing.")
    return catalog, rows


def export(*, partial=False):
    catalog, rows = build_catalog(jobs(), partial=partial)
    root = WORK / "preview" if partial else ROOT
    for folder in ("docs", "data"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    (root / "docs/catalog.json").write_text(
        json.dumps(catalog, separators=(",", ":"), allow_nan=False) + "\n"
    )
    if not partial:
        digest = hashlib.sha256((root / "docs/catalog.json").read_bytes()).hexdigest()
        cli = ROOT / "which_gguf.py"
        cli.write_text(
            re.sub(r'^INDEX_SHA = "[^"]+"$', f'INDEX_SHA = "{digest}"', cli.read_text(), flags=re.M)
        )
    table = pa.Table.from_pylist(rows)
    out = root / "data/gguf.parquet"
    pq.write_table(table, out, compression="zstd", compression_level=9, row_group_size=8192)
    if not pq.read_table(out).equals(table):
        raise ValueError("Parquet readback differs from source plans")
    print(
        "JSON bytes",
        (root / "docs/catalog.json").stat().st_size,
        "Parquet bytes",
        out.stat().st_size,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--partial", action="store_true", help="Write an incomplete preview only inside WORKDIR"
    )
    export(**vars(p.parse_args()))
