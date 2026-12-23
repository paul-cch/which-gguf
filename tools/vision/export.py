"""Publish measured projector costs and matched text-plus-vision CPU buffer plans."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from check_widths import HERE, PADDED, QWEN, build_id
from collect_projectors import INPUTS, ROOT, measures, sidecars

PUBLISHED = "paulccg/Qwen4-35B-A3B-mmproj-GGUF"
STANDARD = "ggml-org/Qwen4-35B-A3B-GGUF"
STANDARD_SHA = "a9a7a9f782a7865bf7df063814d0c7914d4c726979c397f9bcad7bd8a79cc491"
MODEL_REV = "1ee3fe9773cc303b0b553230278ebbd1e851f457"
MTMD = "cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4"


def files(path):
    rows = json.loads(path.read_bytes())
    original = [{**s, **p} for s, p in sidecars()]
    if len(original) != len(rows):
        raise ValueError("Incomplete projector inventory")
    for record, actual in zip(original, rows, strict=True):
        if any(actual[k] != v for k, v in record.items()) or "error" in actual:
            raise ValueError("Mismatched or missing projector")
    local = HERE / "q8.gguf"
    with local.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != PADDED:
            raise ValueError("Unexpected local Q8 file")
    rows.append(
        {
            "repo": PUBLISHED,
            "revision": MODEL_REV,
            "path": "mmproj-Qwen4-35B-A3B-Q8_0.gguf",
            "sha256": PADDED,
            "bytes": local.stat().st_size,
            **measures(local),
        }
    )
    return rows


def options(p):
    yield 0, p["max_tokens"], p["total_bytes"]
    for cap, total in sorted(p["caps"].items(), key=lambda item: int(item[0])):
        yield int(cap), int(cap), total


def suggested(arch, override, maximum):
    # Keep the overrides offered to users within the encoder's documented range.
    if not override:
        return True
    if arch == "gemma4":
        return override <= 1120
    if arch in {"inkling2", "inkling2_loop", "muse-glimmer"}:
        return override <= 4096
    return override <= maximum


def microbatch(projector, maximum):
    if not projector["non_causal"]:
        return 128
    return next(size for size in (512, 1024, 2048) if size >= maximum)


def prepare(catalog, rows, widths):
    sources = {s["repo"]: s for s in catalog["sources"]}
    raw = []
    grouped = {}
    for p in rows:
        first = QWEN if p["repo"] == PUBLISHED else p["repo"]
        if first == p["repo"] and sources[first]["revision"] != p["revision"]:
            raise ValueError("Text and vision snapshots differ")
        span = widths["vision"][p["sha256"]]
        text_repos = [first]
        if p["repo"] == STANDARD and p["sha256"] == STANDARD_SHA:
            text_repos.append(QWEN)
        arches = set()
        for repo in text_repos:
            source = sources[repo]
            if source["base_model"] != sources[first]["base_model"]:
                raise ValueError("Unexpected base model")
            for build in source["variants"]:
                if widths["text"][build_id(build)] != span:
                    raise ValueError("Embedding widths differ")
                arches.add(build["architecture"])
        if len(arches) != 1:
            raise ValueError("Multiple text architectures")
        arch = arches.pop()
        p["width"] = span
        p["text_repos"] = text_repos
        p["choices"] = {}
        for override, limit, total in options(p):
            valid = suggested(arch, override, p["max_tokens"])
            ub = microbatch(p, limit)
            work = total - p["weight_bytes"]
            if work <= 0 or p["bytes"] < sum(p["types"].values()):
                raise ValueError("Inconsistent vision sizes")
            if valid:
                p["choices"][str(override)] = [limit, total, ub]
            raw.append(
                {
                    "repo_id": p["repo"],
                    "revision": p["revision"],
                    "filename": p["path"],
                    "file_sha256": p["sha256"],
                    "file_bytes": p["bytes"],
                    "base_model": sources[first]["base_model"],
                    "text_repo_ids": text_repos,
                    "text_architecture": arch,
                    "embedding_width": span,
                    "image_max_override": override,
                    "image_max_tokens": limit,
                    "in_picker": valid,
                    "non_causal": p["non_causal"],
                    "audio_input": p["audio_in"],
                    "audio_output": p["audio_out"],
                    "tensors": p["tensors"],
                    "storage_bytes_json": json.dumps(p["types"], sort_keys=True),
                    "weight_bytes": p["weight_bytes"],
                    "work_output_bytes": work,
                    "total_bytes": total,
                }
            )
        for repo in text_repos:
            grouped.setdefault(repo, []).append(p)
        for k in ("caps", "total_bytes", "max_tokens"):
            del p[k]
    return raw, grouped


def combined(catalog, groups, batches):
    profiles = catalog["profiles"]
    for source in catalog["sources"]:
        for p in groups.get(source["repo"], []):
            for b in source["variants"]:
                size = sum(f["bytes"] for f in b["files"])
                shared = {
                    "repo_id": source["repo"],
                    "revision": source["revision"],
                    "quant": b["quant"],
                    "build_id": build_id(b),
                    "projector_repo_id": p["repo"],
                    "projector_revision": p["revision"],
                    "projector_filename": p["path"],
                    "projector_sha256": p["sha256"],
                    "model_bytes": b["model_bytes"],
                    "text_file_bytes": size,
                    "projector_file_bytes": p["bytes"],
                    "download_bytes": size + p["bytes"],
                }
                base = profiles[b["profile"]]
                for cap, (limit, total, ub) in p["choices"].items():
                    profile = base if ub == 128 else batches[str(b["profile"])][str(ub)]
                    for kv, contexts in profile.items():
                        for context, (state, work) in contexts.items():
                            normal = base[kv][context]
                            change = state + work - sum(normal)
                            if min(state, work, total) < 0 or change < 0:
                                raise ValueError("Unexpected memory result")
                            yield {
                                **shared,
                                "kv_type": kv,
                                "context_tokens": int(context),
                                "image_max_override": int(cap),
                                "image_max_tokens": limit,
                                "batch": max(512, ub),
                                "microbatch": ub,
                                "context_bytes": state,
                                "compute_bytes": work,
                                "text_batch_delta_bytes": change,
                                "projector_bytes": total,
                                "vision_delta_bytes": change + total,
                                "total_bytes": b["model_bytes"] + state + work + total,
                            }


def save_table(path, entries):
    from itertools import islice

    rows = iter(entries)
    first = pa.Table.from_pylist(list(islice(rows, 8192)))
    if not first.num_rows:
        raise ValueError("No rows")
    stage = path.with_suffix(".tmp")
    with pq.ParquetWriter(
        stage, first.schema, compression="zstd", compression_level=9
    ) as writer:
        writer.write_table(first)
        while chunk := list(islice(rows, 8192)):
            writer.write_table(pa.Table.from_pylist(chunk, schema=first.schema))
    count = pq.ParquetFile(stage).metadata.num_rows
    stage.replace(path)
    print(path.name, count, "rows", path.stat().st_size, "bytes")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projectors", type=Path, default=HERE / "projectors.json")
    parser.add_argument("--batches", type=Path, default=HERE / "batches.json")
    parser.add_argument("--widths", type=Path, default=HERE / "widths.json")
    args = parser.parse_args()
    catalog = json.loads(INPUTS.read_bytes())
    rows = files(args.projectors)
    batches = json.loads(args.batches.read_bytes())
    raw, grouped = prepare(catalog, rows, json.loads(args.widths.read_bytes()))
    sources = [s for s in catalog["sources"] if s["repo"] in grouped]
    index = {
        "schema": 1,
        "snapshot": catalog["snapshot"],
        "mtmd": MTMD,
        "catalog_sha256": hashlib.sha256(INPUTS.read_bytes()).hexdigest(),
        "files": rows,
        "batches": batches,
        "counts": {
            "files": len(rows),
            "distinct_files": len({p["sha256"] for p in rows}),
            "text_repositories": len(sources),
            "models": len({s["name"] for s in sources}),
            "builds": sum(len(s["variants"]) for s in sources),
            "projector_plans": len(raw),
            "in_picker": sum(r["in_picker"] for r in raw),
        },
    }
    out = ROOT / "data"
    index["counts"]["combined_plans"] = save_table(
        out / "vision_plans.parquet", combined(catalog, grouped, batches)
    )
    save_table(out / "vision.parquet", raw)
    bundle = ROOT / "docs" / "vision.json"
    bundle.write_text(
        json.dumps(index, separators=(",", ":"), sort_keys=True) + "\n"
    )
    digest = hashlib.sha256(bundle.read_bytes()).hexdigest()
    cli = ROOT / "which_gguf.py"
    updated, count = re.subn(
        r'^VISION_SHA = "[^"]+"$', f'VISION_SHA = "{digest}"', cli.read_text(), flags=re.M
    )
    if count != 1:
        raise ValueError("Missing or repeated CLI checksum")
    cli.write_text(updated)
    print(index["counts"])


if __name__ == "__main__":
    main()
