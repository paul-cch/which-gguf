"""Verify the b13638 logs and reconstruct KV storage before rounding."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
PAGE = ROOT / "docs/kv-cache"
REV = "cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4"
PROTOCOL = "7617ac8871e01b174a5089fd3967a0047cfe3299"
CORPUS = "173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08"
BLOCK = {"f16": 64, "q8_0": 34, "q4_0": 18}  # bytes per 32 elements
TYPES = tuple(BLOCK)
BLOCK.update(iq4_nl=18, q4_1=20, q5_0=22, q5_1=24)
GRID = tuple(itertools.product(TYPES, repeat=2))
CHUNKS = 8
MIB = 2**20
TEXT = {
    "repo_id",
    "revision",
    "file_sha256",
    "input_sha256",
    "runtime_revision",
    "quant",
    "key_type",
    "value_type",
}
READINGS = [f"cumulative_ppl_{n}" for n in range(1, CHUNKS + 1)]
REAL = {"ppl", "relative_ppl", "recurrent_mib", *READINGS}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def one(pattern, text):
    found = re.findall(pattern, text)
    require(len(found) == 1, f"Expected exactly one match for {pattern}")
    return found[0]


def shape(log, key, value, *, rotate=True):
    """Cross-check every cache, including both caches on sliding-window models."""
    totals = re.findall(r"llama_kv_cache:\s+CPU KV buffer size =\s+([\d.]+) MiB", log)
    found = re.findall(
        r"llama_kv_cache: size =\s+([\d.]+) MiB \(\s*(\d+) cells,\s*(\d+) layers,"
        r"\s*1/1 seqs\), K \((\w+)\):\s+([\d.]+) MiB, V \((\w+)\):\s+([\d.]+) MiB",
        log,
    )
    require(
        len(found) == len(totals) == log.count("llama_kv_cache: size =") > 0,
        "Missing KV allocations",
    )
    widths = [
        int(one(rf"print_info: n_embd_{side}_gqa\s+= (\d+)", log)) for side in "kv"
    ]
    require(widths[0] == widths[1] > 0 and not widths[0] % 32, "Unexpected KV width")
    amounts = [0, 0]
    for (total, cells, layers, k, kb, v, vb), buffer in zip(found, totals, strict=True):
        require((k, v) == (key, value), "Wrong KV format")
        blocks = int(cells) * int(layers) * widths[0] // 32
        sizes = [blocks * BLOCK[k], blocks * BLOCK[v]]
        for i, size in enumerate(sizes):
            require(
                size > 0 and f"{size / MIB:.2f}" == (kb, vb)[i], "Wrong component size"
            )
            amounts[i] += size
        require(f"{sum(sizes) / MIB:.2f}" == total == buffer, "Wrong KV total")
    result = dict(key_bytes=amounts[0], value_bytes=amounts[1], kv_bytes=sum(amounts))
    for side, fmt in zip("kv", (key, value), strict=True):
        rotations = re.findall(rf"llama_kv_cache: n_rot_{side} = (\d+),", log)
        require(
            len(rotations) == len(totals) and len(set(rotations)) == 1,
            "Missing rotation",
        )
        rotation = int(rotations[0])
        require((rotation > 0) == (rotate and fmt != "f16"), "Unexpected rotation")
        result[f"rotation_{side}"] = rotation
    states = re.findall(r"llama_memory_recurrent: size =\s+([\d.]+) MiB", log)
    require(
        len(states) <= 1 and len(states) == log.count("llama_memory_recurrent: size ="),
        "Unrecognized recurrent state",
    )
    result["recurrent_mib"] = float(states[0]) if states else 0.0
    return result


def readings(log):
    require(
        log.count("n_threads = 2 (n_threads_batch = 2)") == 1
        and "REPACK = 1" in log
        and "CPU_REPACK model buffer size" in log,
        "Wrong CPU backend settings",
    )
    require(
        one(r"prompt eval time =\s+[\d.]+ ms /\s+(\d+) tokens", log) == "16384",
        "Incomplete prefill",
    )
    for key, expected in (
        ("n_seq_max", "1"),
        ("n_ctx", "2048"),
        ("n_batch", "512"),
        ("n_ubatch", "128"),
        ("flash_attn", "enabled"),
    ):
        require(
            one(rf"llama_context: {key}\s+= (\S+)", log) == expected, f"Wrong {key}"
        )
    require(
        log.count(
            "calculating perplexity over 8 chunks, n_ctx=2048, batch_size=512, n_seq=1"
        )
        == 1,
        "Wrong scoring protocol",
    )
    parts = one(r"(?m)^(\[1\].*)$", log).strip().split(",")
    require(len(parts) == CHUNKS + 1 and not parts[-1], "Truncated chunk list")
    values = []
    for i, part in enumerate(parts[:-1], 1):
        match = re.fullmatch(rf"\[{i}\](\d+\.\d{{4}})", part)
        require(match and 1 <= float(match[1]) < math.inf, "Invalid chunk or order")
        values.append(float(match[1]))
    final = float(one(r"Final estimate: PPL = (\d+\.\d{4}) \+/-", log))
    require(final == values[-1], "Final and cumulative perplexities disagree")
    return dict(ppl=final, **dict(zip(READINGS, values, strict=True)))


def models():
    index = json.loads((ROOT / "docs/catalog.json").read_bytes())
    items = []
    for source in index["sources"]:
        weights = {
            v["quant"]: v
            for v in source["variants"]
            if v["quant"] in ("Q3_K_M", "Q4_K_M")
        }
        if len(weights) == 2 and all(
            v["parameters"] <= 10**9 and v["context_limit"] >= 8192
            for v in weights.values()
        ):
            b = weights["Q4_K_M"]
            (f,) = b["files"]
            items.append(
                (b["parameters"], source["name"], source["repo"], source["revision"], f)
            )
    require(len(items) == 6, "Catalog cohort changed")
    return sorted(items)


def raw_row(folder, stem, model, key, value, *, rotate=True):
    _, _, repo, revision, file = model
    raw = (folder / f"{stem}.log").read_bytes()
    receipt = json.loads((folder / f"{stem}.exit").read_bytes())
    require(
        receipt == {"exit": 0, "sha256": hashlib.sha256(raw).hexdigest()}, "Log changed"
    )
    log = raw.decode(errors="replace")
    path = one(r"tensors from (.+?) \(version GGUF V3", log)
    require(
        path.endswith(
            ("/" + file["sha256"] + ".gguf", f"/snapshots/{revision}/" + file["path"])
        ),
        "Wrong weight file",
    )
    row = dict(
        repo_id=repo,
        revision=revision,
        quant="Q4_K_M",
        file_sha256=file["sha256"],
        context_tokens=2048,
        key_type=key,
        value_type=value,
        chunks=CHUNKS,
        predictions=8184,
        **readings(log),
    )
    checkpoint = json.loads((folder / f"{stem}.json").read_bytes())
    require(
        all(checkpoint[k] == v for k, v in row.items()), "Checkpoint disagrees with log"
    )
    return dict(
        **row,
        **shape(log, key, value, rotate=rotate),
        input_sha256=CORPUS,
        runtime_revision=REV,
    )


def add_context(folder, stem, row, reference):
    """Reconstruct auxiliary buffers separately from the quantized K/V data."""
    log = (folder / f"{stem}.log").read_text(errors="replace")
    layers = [
        int(n)
        for n in re.findall(r"llama_kv_cache: size =[^\n]+?cells,\s*(\d+) layers,", log)
    ]
    sizes = re.findall(
        r"init_rotation:\s+CPU rotation buffer size =\s+([\d.]+) MiB", log
    )
    each = 4 * (row["rotation_k"] ** 2 + row["rotation_v"] ** 2)
    require(
        layers and sizes == ([f"{each * n / MIB:.2f}" for n in layers] if each else []),
        "Rotation allocation disagrees with matrix dimensions",
    )
    require(reference["file_sha256"] == row["file_sha256"], "Different F16 file")
    # Equal K and V shapes. The loaded F16 control has no rotation buffers.
    blocks = row["key_bytes"] // BLOCK[row["key_type"]]
    recurrent = reference["context_bytes"] - 2 * BLOCK["f16"] * blocks
    require(
        recurrent >= 0 and f"{recurrent / MIB:.2f}" == f"{row['recurrent_mib']:.2f}",
        "Recurrent state disagrees with the loaded control",
    )
    row.update(
        kv_layers=sum(layers),
        rotation_bytes=each * sum(layers),
        recurrent_bytes=recurrent,
        context_bytes=row["kv_bytes"] + each * sum(layers) + recurrent,
    )


def loaded():
    rows = decode(DATA / "mixed-loaded.csv")
    result = {(r["repo_id"], r["key_type"], r["value_type"]): r for r in rows}
    require(len(rows) == len(result) == 18, "Incomplete loaded controls")
    return result


def rebuild(folder):
    from mixed import FLAGS, LIBS

    plan = json.loads((folder / "protocol.json").read_bytes())
    cohort = models()
    require(
        plan
        == dict(
            protocol=PROTOCOL,
            corpus=CORPUS,
            flags=FLAGS,
            types=list(TYPES),
            runtime=LIBS,
            models=[[r, rev, f["sha256"]] for _, _, r, rev, f in cohort],
        ),
        "Wrong experiment",
    )
    rows = []
    controls = loaded()
    with (folder / "mixed.csv").open(newline="") as stream:
        original = list(csv.DictReader(stream))
    for i, model in enumerate(cohort):
        for k, v in GRID:
            stem = f"{i}-{k}-{v}"
            row = raw_row(folder, stem, model, k, v)
            add_context(folder, stem, row, controls[row["repo_id"], "f16", "f16"])
            saved = json.loads((folder / f"{stem}.json").read_bytes())
            require(
                original[len(rows)] == {k: str(v) for k, v in saved.items()},
                "Raw CSV changed",
            )
            if k == v == "f16":
                reference = row["ppl"]
            row["relative_ppl"] = row["ppl"] / reference
            rows.append(row)
    require(len(rows) == len(original), "Row count mismatch")
    return rows


def decode(path):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        require(
            len(reader.fieldnames) == len(set(reader.fieldnames)), "Repeated column"
        )
        return [
            {
                k: v if k in TEXT else (float(v) if k in REAL else int(v))
                for k, v in row.items()
            }
            for row in reader
        ]


def csv_bytes(rows):
    dest = io.StringIO()
    writer = csv.DictWriter(dest, rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return dest.getvalue().encode()


def chunk_interval(row, n):
    """Bounds from 4-decimal cumulative readings. These are not sampling errors."""
    require(1 <= n <= CHUNKS, "Bad chunk number")
    curr = row[READINGS[n - 1]]
    prev = row[READINGS[n - 2]] if n > 1 else 1
    # Allow one full last-place unit for display and floating-point roundoff.
    return tuple(
        (curr + epsilon) ** n / (prev - epsilon) ** (n - 1)
        for epsilon in (-0.0001, 0.0001)
    )


def paired(a, b):
    """How often is the first perplexity smaller even after rounding?"""
    require(a["kv_bytes"] == b["kv_bytes"], "Different KV budgets")
    require(a["file_sha256"] == b["file_sha256"], "Different weights")
    less = more = 0
    for n in range(1, CHUNKS + 1):
        x, y = chunk_interval(a, n), chunk_interval(b, n)
        less += x[1] < y[0]
        more += x[0] > y[1]
    return dict(
        ratio=a["ppl"] / b["ppl"],
        lower=less,
        higher=more,
        unresolved=CHUNKS - less - more,
    )


def report(rows):
    cohort = models()
    controls = loaded()
    require(len(rows) == len(cohort) * len(GRID), "Missing or extra run")
    results = []
    for i, (_, name, repo, revision, f) in enumerate(cohort):
        group = rows[i * len(GRID) : (i + 1) * len(GRID)]
        require(
            len({r["recurrent_mib"] for r in group}) == 1, "Recurrent state changed"
        )
        group_blocks = set()
        for r, (k, v) in zip(group, GRID, strict=True):
            require(
                (r["repo_id"], r["revision"], r["file_sha256"], r["quant"])
                == (repo, revision, f["sha256"], "Q4_K_M"),
                "Wrong model or file",
            )
            require(
                r["input_sha256"] == CORPUS and r["runtime_revision"] == REV,
                "Wrong test input or build",
            )
            require(
                (r["key_type"], r["value_type"]) == (k, v),
                "Duplicate or missing format",
            )
            require(
                (r["context_tokens"], r["chunks"], r["predictions"])
                == (2048, CHUNKS, 8184),
                "Wrong sample size",
            )
            require(
                all(1 <= r[c] < math.inf for c in READINGS)
                and r["ppl"] == r[READINGS[-1]],
                "Invalid cumulative reading",
            )
            require(r["relative_ppl"] == r["ppl"] / group[0]["ppl"], "Wrong baseline")
            require(
                r["kv_bytes"] == r["key_bytes"] + r["value_bytes"] > 0,
                "Invalid KV total",
            )
            for side, fmt in (("key", k), ("value", v)):
                count, remainder = divmod(r[side + "_bytes"], BLOCK[fmt])
                require(count > 0 and not remainder, "Invalid block size")
                group_blocks.add(count)
                rotation = r["rotation_" + side[0]]
                require(
                    rotation == 0 if fmt == "f16" else rotation in (64, 128, 256),
                    "Unexpected rotation",
                )
            rotations = (
                4 * r["kv_layers"] * (r["rotation_k"] ** 2 + r["rotation_v"] ** 2)
            )
            require(
                rotations == r["rotation_bytes"]
                and r["kv_layers"] > 0
                and r["context_bytes"]
                == r["kv_bytes"] + rotations + r["recurrent_bytes"]
                and r["recurrent_bytes"] >= 0
                and f"{r['recurrent_bytes'] / MIB:.2f}" == f"{r['recurrent_mib']:.2f}",
                "Inconsistent context allocation",
            )
            if (k, v) in (GRID[0], GRID[5], GRID[7]):
                check = controls[repo, k, v]
                require(
                    all(
                        r[field] == check[field]
                        for field in (
                            "revision",
                            "file_sha256",
                            "quant",
                            "context_tokens",
                            "context_bytes",
                        )
                    ),
                    "Different context size with the full file",
                )
        for field in ("kv_layers", "recurrent_bytes"):
            require(len({r[field] for r in group}) == 1, f"Changing {field}")
        require(len(group_blocks) == 1, "KV dimensions changed")
        comparison = paired(group[5], group[7])
        cells = [
            dict(
                ppl=r["ppl"],
                key=r["key_bytes"],
                value=r["value_bytes"],
                rotation=r["rotation_bytes"],
                context=r["context_bytes"],
            )
            for r in group
        ]
        results.append(
            dict(
                name=name,
                repo=repo,
                revision=revision,
                path=f["path"],
                bytes=f["bytes"],
                sha256=f["sha256"],
                cells=cells,
                state=group[0]["recurrent_bytes"],
                paired=comparison,
            )
        )
    return dict(
        runtime=REV,
        protocol=PROTOCOL,
        corpus=CORPUS,
        formats=TYPES,
        csv_sha256=hashlib.sha256(csv_bytes(rows)).hexdigest(),
        results=results,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--logs", type=Path, help="Directory with 54 completed mixed.py runs"
    )
    parser.add_argument(
        "--write", action="store_true", help="Regenerate all tables from --logs"
    )
    args = parser.parse_args()
    if args.write and not args.logs:
        parser.error("--write requires --logs")
    import pyarrow as pa
    import pyarrow.parquet as pq

    csv_file, parquet = DATA / "mixed-cache.csv", DATA / "mixed_cache.parquet"
    rows = rebuild(args.logs) if args.logs else decode(csv_file)
    summary = report(rows)
    # A small script also works when the reader opens the downloaded page offline.
    js = (
        "window.KV_STUDY="
        + json.dumps(summary, separators=(",", ":"), allow_nan=False)
        + ";\n"
    )
    if args.write:
        PAGE.mkdir(exist_ok=True)
        csv_file.write_bytes(csv_bytes(rows))
        pq.write_table(pa.Table.from_pylist(rows), parquet, compression="zstd")
        (PAGE / "results.js").write_text(js)
        (PAGE / "mixed-cache.csv").write_bytes(csv_file.read_bytes())
    for path in (csv_file, PAGE / "mixed-cache.csv"):
        require(
            path.read_bytes() == csv_bytes(rows) and decode(path) == rows,
            "CSV mismatch",
        )
    require(pq.read_table(parquet).to_pylist() == rows, "Parquet mismatch")
    require((PAGE / "results.js").read_text() == js, "Browser data mismatch")
    print(len(rows), "runs,", sum(r["predictions"] for r in rows), "scored predictions")
    for item in summary["results"]:
        cells = item["cells"]
        print(
            item["name"],
            "mixed",
            item["paired"],
            "all Q4 / F16",
            round(cells[-1]["ppl"] / cells[0]["ppl"], 4),
        )


if __name__ == "__main__":
    main()
