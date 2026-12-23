"""Summarize on-disk GGML storage types from the cached tensor directories."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections import Counter

import pyarrow as pa
import pyarrow.parquet as pq
from collect import ROOT, WORK

QWEN = "Qwen4-35B-A3B"
PLE = "per_layer_token_embd.weight"


def directory(part, cache):
    key = part["sha256"]
    assert re.fullmatch(r"[a-f0-9]{64}", key)
    path = WORK / "headers" / key
    target = cache / key
    if not target.exists():
        result = subprocess.run(
            ["prlimit", "--as=1610612736", "--cpu=60", "--core=0", "--", WORK / "tensors", path],
            capture_output=True, check=True, timeout=90,
        )
        tmp = target.with_suffix(".tmp")
        tmp.write_bytes(result.stdout)
        tmp.replace(target)
    header, *rows = target.read_text().splitlines()
    count, start, alignment = map(int, header.split("\t"))
    if count != len(rows) or start != path.stat().st_size or alignment <= 0:
        raise ValueError(f"Inconsistent header in {part['path']}")
    previous = 0
    for row in rows:
        name, tp, elements, offset, size = row.split("\t")
        elements, offset, size = int(elements), int(offset), int(size)
        if not (re.fullmatch(r"\w+", tp) and size > 0 and elements > 0):
            raise ValueError(f"Unexpected storage type or shape in {part['path']}")
        if offset % alignment or not 0 <= offset - previous < alignment:
            raise ValueError(f"Noncontiguous tensors in {part['path']}")
        previous = offset + size
        yield name, tp.upper(), elements, size
    if not 0 <= part["bytes"] - start - previous < alignment:
        raise ValueError(f"File length mismatch in {part['path']}")


def summarize(source, variant, cache):
    files = variant["files"]
    disk = sum(p["bytes"] for p in files)
    sizes, params, counts = Counter(), Counter(), Counter()
    example = source["name"] == QWEN and variant["quant"] in {"Q8_0", "Q4_K_M", "UD-Q4_K_M"}
    detail = {}
    seen = set()
    for part in files:
        for name, tp, elements, size in directory(part, cache):
            if name in seen:
                raise ValueError(f"Duplicate tensor in {source['repo']}")
            seen.add(name)
            sizes[tp] += size
            params[tp] += elements
            counts[tp] += 1
            if example:
                detail[name] = (tp, elements, size)
    if sum(params.values()) != variant["parameters"] or sum(sizes.values()) > disk:
        raise ValueError(f"Inconsistent totals for {source['repo']} {variant['quant']}")
    total = sum(sizes.values())
    key = "|".join(f["sha256"] for f in files)
    rows = [
        dict(
            model=source["name"], quant=variant["quant"], storage_type=tp,
            tensor_count=counts[tp], elements=params[tp], tensor_bytes=sizes[tp],
            repo_id=source["repo"], revision=source["revision"], architecture=variant["architecture"],
            file_bytes=disk, all_tensor_bytes=total, all_elements=variant["parameters"],
            all_tensors=len(seen), shard_count=len(files),
            build_id=hashlib.sha256(key.encode()).hexdigest(),
        )
        for tp in sorted(sizes, key=lambda x: (-sizes[x], x))
    ]
    return rows, detail


def qwen_example(source, variant, tensors, row, profiles):
    """Separate the lazy per-layer embedding and optional MTP block in these releases."""
    if variant["architecture"] != "qwen4exp" or variant["layers"] != 40:
        raise ValueError("Check Qwen4 block numbering against the pinned loader")
    tp, elements, emb = tensors[PLE]
    mtp = [v for k, v in tensors.items() if k.startswith("blk.40.")]
    if mtp and "blk.40.nextn.eh_proj.weight" not in tensors:
        raise ValueError("Unexpected final block")
    if emb != variant["lazy_bytes"]:
        raise ValueError("Unexpected lazy memory in Qwen4")
    draft = sum(v[2] for v in mtp)
    profile = profiles[variant["profile"]]["f16"]
    return {
        "repo": source["repo"], "revision": source["revision"], "quant": variant["quant"],
        "parts": row["shard_count"], "disk": row["file_bytes"],
        "table_type": tp, "table_elements": elements, "table": emb,
        "mtp": draft, "mtp_tensors": len(mtp),
        "other": row["all_tensor_bytes"] - emb - draft,
        "other_tensors": row["all_tensors"] - 1 - len(mtp),
        "overhead": row["file_bytes"] - row["all_tensor_bytes"],
        "model": variant["model_bytes"],
        "plans": {n: variant["model_bytes"] + sum(pair) for n, pair in profile.items()},
    }


def main():
    index = json.loads((ROOT / "docs/catalog.json").read_text())
    cache = WORK / "tensor-directories"
    cache.mkdir(exist_ok=True)
    records, mixes, examples = [], {}, []
    for i, source in enumerate(index["sources"], 1):
        for v in source["variants"]:
            rows, detail = summarize(source, v, cache)
            records.extend(rows)
            key = source["repo"] + ":" + v["quant"]
            mixes[key] = [[r["storage_type"], r["tensor_bytes"], r["elements"], r["tensor_count"]]
                          for r in rows]
            if detail:
                examples.append(qwen_example(source, v, detail, rows[0], index["profiles"]))
        if i % 20 == 0:
            print(f"{i} sources, {len(mixes)} builds, {len(records)} type rows", flush=True)
    if len(mixes) != index["counts"]["builds"]:
        raise ValueError("Incomplete coverage")
    table = pa.Table.from_pylist(records)
    out = ROOT / "data/tensor_types.parquet"
    pq.write_table(table, out, compression="zstd", compression_level=9, row_group_size=8192)
    if not pq.read_table(out).equals(table):
        raise ValueError("Tensor Parquet readback failed")
    docs = ROOT / "docs"
    guide = docs / "qwen4-gguf-sizes"
    guide.mkdir(exist_ok=True)
    (guide / "files.json").write_text(json.dumps(examples, indent=2) + "\n")
    (docs / "tensor-types.json").write_text(json.dumps(mixes, separators=(",", ":")) + "\n")
    print(f"{len(mixes)} builds, {len(records)} type rows, {len(examples)} Qwen4 examples")


if __name__ == "__main__":
    main()
