"""Audit the published cache comparison and rebuild its per-model summaries."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
WEB = ROOT / "docs/cache-vs-weights"
CORPUS_SHA = "173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08"
PROTOCOL = "db7fb6da79539b8f22899c71781c6bae5a409a23"
SETTINGS = {
    "reference": ("Q4_K_M", "f16"),
    "q8_cache": ("Q4_K_M", "q8_0"),
    "q4_cache": ("Q4_K_M", "q4_0"),
    "q3_weights": ("Q3_K_M", "f16"),
}
BANDS = {1024: 2048, 2048: 4096, 4096: 8192}
TEXT = {"repo_id", "revision", "quant", "kv_type", "input_sha256", "file_sha256"}
FLOAT = {"sum_kl_nats", "sum_nll_nats"}
INT = {
    "prefix_from",
    "prefix_to_exclusive",
    "predictions",
    "top1_changes",
    "top1_correct",
    "vocab",
    "tokens",
    "start",
    "bos",
    "loaded_buffer_bytes",
    "context_tokens",
    "window",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        require(
            set(reader.fieldnames) == TEXT | FLOAT | INT
            and len(reader.fieldnames) == len(TEXT | FLOAT | INT),
            "Unexpected public columns",
        )
        return [
            {
                k: v if k in TEXT else float(v) if k in FLOAT else int(v)
                for k, v in row.items()
            }
            for row in reader
        ]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def eligible(index):
    cases = {}
    for source in index["sources"]:
        builds = {
            b["quant"]: b
            for b in source["variants"]
            if b["parameters"] <= 10**9
            and b["quant"] in ("Q4_K_M", "Q3_K_M")
            and b["context_limit"] >= 8192
        }
        if len(builds) != 2:
            continue
        key = source["repo"]
        require(
            key not in cases and all(len(b["files"]) == 1 for b in builds.values()),
            "Expected a single file per variant",
        )
        cases[key] = {
            "name": source["name"],
            "repo": key,
            "revision": source["revision"],
            "builds": builds,
        }
    require(len(cases) == 6, "Different set of qualifying models")
    return cases


def validate(rows, index):
    cases = eligible(index)
    expected = set(itertools.product(cases, SETTINGS, range(8), BANDS))
    modes = {pair: key for key, pair in SETTINGS.items()}
    keys = {}
    for r in rows:
        mode = modes[(r["quant"], r["kv_type"])]
        key = (r["repo_id"], mode, r["window"], r["prefix_from"])
        require(key in expected, "Duplicate or unexpected result")
        expected.remove(key)
        keys[key] = r
        source = cases[key[0]]
        b = source["builds"][r["quant"]]
        shape = index["profiles"][b["profile"]][r["kv_type"]]["8192"]
        require(
            r["revision"] == source["revision"]
            and r["file_sha256"] == b["files"][0]["sha256"],
            "File mismatch",
        )
        require(
            r["loaded_buffer_bytes"] == b["model_bytes"] + sum(shape),
            "Different loaded buffers",
        )
        require(
            r["prefix_to_exclusive"] == BANDS[key[3]] and r["context_tokens"] == 8192,
            "Wrong prefix range",
        )
        n = r["predictions"]
        require(n == (BANDS[key[3]] - key[3]) // 8, "Unexpected number of predictions")
        require(
            0 <= r["top1_changes"] <= n
            and 0 <= r["top1_correct"] <= n
            and all(math.isfinite(r[k]) and r[k] >= 0 for k in FLOAT),
            "Invalid counts or sums",
        )
        require(
            r["bos"] in (0, 1)
            and 2 <= r["vocab"] <= 300000
            and r["tokens"] >= 65536
            and r["start"] == r["window"] * r["tokens"] // 8
            and r["start"] + 8192 - r["bos"] <= r["tokens"]
            and re.fullmatch("[a-f0-9]{64}", r["input_sha256"]),
            "Window mismatch",
        )
        if mode == "reference":
            require(
                r["sum_kl_nats"] == 0 and r["top1_changes"] == 0,
                "Reference self-comparison failed",
            )
    require(not expected and len(rows) == 576, "Missing result groups")
    require(sum(r["predictions"] for r in rows) == 172032, "Unexpected study size")
    for repo in cases:
        sub = [r for r in rows if r["repo_id"] == repo]
        require(
            len({(r["bos"], r["vocab"], r["tokens"]) for r in sub}) == 1,
            "Tokenizer settings changed",
        )
        require(
            len({r["input_sha256"] for r in sub}) == 8,
            "Repeated or inconsistent input IDs",
        )
        for window in range(8):
            group = [r for r in sub if r["window"] == window]
            require(
                len({r["input_sha256"] for r in group}) == 1,
                "Different tokens across conditions",
            )
            for r in group:
                ref = keys[repo, "reference", window, r["prefix_from"]]
                require(
                    abs(r["top1_correct"] - ref["top1_correct"]) <= r["top1_changes"],
                    "More changed hits than changed choices",
                )
    return cases, keys


def aggregate(test, ref):
    n = sum(row["predictions"] for row in test)
    require(n > 0 and n == sum(row["predictions"] for row in ref), "Unpaired sample")
    loss = math.fsum(r["sum_nll_nats"] for r in test) / n
    original = math.fsum(r["sum_nll_nats"] for r in ref) / n
    return {
        "n": n,
        "kl": math.fsum(r["sum_kl_nats"] for r in test) / n,
        "changed": sum(r["top1_changes"] for r in test),
        "correct": sum(r["top1_correct"] for r in test),
        "nll": loss,
        "nll_delta": loss - original,
        "ppl_ratio": math.exp(loss - original),
    }


def report(rows, index):
    cases, keys = validate(rows, index)
    models = []
    for repo, item in cases.items():

        def sample(mode, windows=range(8), bands=BANDS, repo=repo):
            pairs = [
                (keys[repo, mode, w, t], keys[repo, "reference", w, t])
                for w in windows
                for t in bands
            ]
            return aggregate(*zip(*pairs, strict=True))

        base = keys[repo, "reference", 0, 1024]["loaded_buffer_bytes"]
        profiles = {}
        for name, (quant, kv) in SETTINGS.items():
            row = keys[repo, name, 0, 1024]
            total = row["loaded_buffer_bytes"]
            windows = [sample(name, [i]) for i in range(8)]
            all_rows = sample(name)
            bands = [sample(name, bands=[b]) for b in BANDS]
            for band, start in zip(bands, BANDS, strict=True):
                band["window_kl"] = [sample(name, [w], [start])["kl"] for w in range(8)]
            for split in (windows, bands):
                require(
                    sum(s["n"] for s in split) == all_rows["n"] == 7168,
                    "Incomplete summary",
                )
                for k in ("kl", "nll", "nll_delta"):
                    require(
                        math.isclose(
                            math.fsum(s[k] * s["n"] for s in split) / 7168,
                            all_rows[k],
                            rel_tol=1e-12,
                            abs_tol=1e-12,
                        ),
                        "Pooling mismatch",
                    )
                for k in ("changed", "correct"):
                    require(sum(s[k] for s in split) == all_rows[k], "Incorrect count")
            profiles[name] = {
                "quant": quant,
                "kv": kv,
                "bytes": total,
                "saved": base - total,
                "sha256": row["file_sha256"],
                "all": all_rows,
                "windows": windows,
                "bands": bands,
            }
        models.append(
            {
                "name": item["name"],
                "repo": repo,
                "revision": item["revision"],
                "profiles": profiles,
            }
        )
    models.sort(key=lambda m: m["profiles"]["reference"]["bytes"])
    return {
        "schema": 1,
        "protocol": PROTOCOL,
        "corpus_sha256": CORPUS_SHA,
        "llama_cpp": index["llama_cpp"],
        "bands": [list(pair) for pair in BANDS.items()],
        "models": models,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DATA / "cache-study.csv")
    parser.add_argument(
        "--write",
        action="store_true",
        help="write the validated Parquet file and interactive summary",
    )
    args = parser.parse_args()
    rows = read(args.csv)
    index = json.loads((ROOT / "docs/catalog.json").read_bytes())
    summary = report(rows, index)
    summary.update(csv_sha256=digest(args.csv))
    if args.write:
        import pyarrow as pa
        import pyarrow.parquet as pq

        dest = DATA / "cache_quality.parquet"
        table = pa.Table.from_pylist(rows)
        pq.write_table(table, dest, compression="zstd")
        require(table.equals(pq.read_table(dest)), "Parquet round trip failed")
        target = DATA / "cache-study.csv"
        if target.resolve() != args.csv.resolve():
            target.write_bytes(args.csv.read_bytes())
        (WEB / "quality.json").write_text(
            json.dumps(summary, separators=(",", ":"), allow_nan=False) + "\n"
        )
    for m in summary["models"]:
        print(m["name"])
        for name, p in m["profiles"].items():
            stats = p["all"]
            print(
                f"  {name:12} {p['saved'] / 2**20:7.2f} MiB   KL {stats['kl']:.6f}  "
                f"changed {stats['changed']:4d}  correct {stats['correct']:4d}  "
                f"PPL ratio {stats['ppl_ratio']:.5f}"
            )


if __name__ == "__main__":
    main()
