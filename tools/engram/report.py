"""Recompute the paired Qwen4 table scores and prepare the download planner."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUT = ROOT / "docs" / "qwen4-engram"
FIRST_SHA = "8f74f0d5a9dda914c5dc2046249002d529cdbb84155559514921779d68b61810"
FIRST_BYTES = 19_360_743_520
TABLES = {
    "IQ4_NL": (
        11_520_258_240,
        "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
    ),
    "Q2_0": (
        5_760_129_216,
        "fa47cd3ed7c192b63638bcecc5aeef959f65683b91123b45ed75c17f8121bb01",
    ),
    "PTQ1_0": (
        4_480_100_544,
        "1de3c4e9e8e25d24a82992d004de9e07ac51fad99852c82189c13faf604ce026",
    ),
}
CONTEXTS = (2048, 8192, 32768, 65536, 131072, 262144)
CACHES = ("f16", "q8_0", "q4_0")


IQ2_SHA = "a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b"
IQ2_BYTES = 11_876_524_128
IQ2_TABLES = {
    "IQ4_NL": TABLES["IQ4_NL"],
    "PTQ1_0": (
        4_480_100_544,
        "fc257e067629de876bbaa2c16ffc64de77b9eb09be0f6f7409970218ddbd46d8",
    ),
}


def scores(
    path,
    quant="UD-Q3_K_XL",
    first_sha=FIRST_SHA,
    first_bytes=FIRST_BYTES,
    tables=TABLES,
):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(tables) * 16:
        raise ValueError("Missing or repeated table results")
    windows = []
    result = {}
    for table, (size, sha) in tables.items():
        subset = sorted(
            (r for r in rows if r["table"] == table), key=lambda r: int(r["window"])
        )
        if len(subset) != 16:
            raise ValueError("Expected 16 windows per table")
        for i, row in enumerate(subset):
            key = (int(row["start"]), row["input_sha256"])
            if table == "IQ4_NL":
                if key[0] != i * 297193 // 16 or len(bytes.fromhex(key[1])) != 32:
                    raise ValueError("Unexpected token sample")
                windows.append(key)
            if (
                int(row["window"]) != i
                or key != windows[i]
                or int(row["predictions"]) != 256
                or int(row["input_tokens"]) != 512
                or row["adds_bos"] != "False"
                or row["text_quant"] != quant
                or row["text_sha256"] != first_sha
                or (int(row["table_bytes"]), row["table_sha256"]) != (size, sha)
            ):
                raise ValueError("Unpaired conditions or changed weights")
            if not (
                0 <= int(row["top1_correct"]) <= 256
                and 0 <= int(row["top1_changes"]) <= 256
                and 0 <= float(row["sum_kl_nats"]) < math.inf
                and 0 < float(row["sum_nll_nats"]) < math.inf
            ):
                raise ValueError("Invalid metric")
        count = sum(int(r["predictions"]) for r in subset)
        loss = math.fsum(float(r["sum_nll_nats"]) for r in subset) / count
        kl = math.fsum(float(r["sum_kl_nats"]) for r in subset) / count
        changed = sum(int(r["top1_changes"]) for r in subset)
        if table == "IQ4_NL" and (changed or kl):
            raise ValueError("Failed self-comparison")
        result[table] = {
            "bytes": size,
            "sha256": sha,
            "total_bytes": size + first_bytes,
            "predictions": count,
            "top1_changes": changed,
            "top1_correct": sum(int(r["top1_correct"]) for r in subset),
            "mean_kl_nats": kl,
            "perplexity": math.exp(loss),
            "mean_nll_nats": loss,
            "window_nll_nats": [float(r["sum_nll_nats"]) / 256 for r in subset],
        }
    return result


def plans(runtime, names=("Q2_0", "PTQ1_0")):
    if runtime["stage"] != "complete" or set(runtime["runs"]) != set(names):
        raise ValueError("Unexpected runtime results")
    result = {}
    for table, smoke in runtime["runs"].items():
        if (
            smoke["stage"] != "passed"
            or not smoke["answer_matches"]
            or smoke["code"] != 0
            or smoke["peak_rss_kib"] <= 0
        ):
            raise ValueError("Failed chat test")
        result[table] = {kv: {} for kv in CACHES}
    for r in runtime["plans"]:
        dest = result[r["table"]][r["kv_type"]]
        ctx = r["context_tokens"]
        if (
            ctx in dest
            or ctx not in CONTEXTS
            or not 0 <= r["self"] - r["model"] - r["context"] - r["compute"] <= 3
        ):
            raise ValueError("Bad or duplicate allocation")
        dest[ctx] = r["self"]
    if any(
        sorted(cache) != list(CONTEXTS)
        for table in result.values()
        for cache in table.values()
    ):
        raise ValueError("Incomplete context series")
    return result


def build(quant, first_sha, first_bytes, tables, source, runtime, result, plans_path):
    if hashlib.sha256(source.read_bytes()).hexdigest() != runtime["quality_sha256"]:
        raise ValueError("Wrong scores for this run")
    report = {
        "text_quant": quant,
        "text_sha256": first_sha,
        "text_bytes": first_bytes,
        "release": "b13638",
        "tables": scores(source, quant, first_sha, first_bytes, tables),
        "plan_mib": plans(runtime, set(tables) - {"IQ4_NL"}),
        "peak_rss_kib": {k: v["peak_rss_kib"] for k, v in runtime["runs"].items()},
        "source_sha256": runtime["quality_sha256"],
    }
    result.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with plans_path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        keys = [
            "table",
            "kv_type",
            "context_tokens",
            "model",
            "context",
            "compute",
            "self",
        ]
        writer.writerow(
            keys[:3] + ["model_mib", "context_mib", "compute_mib", "total_mib"]
        )
        for r in runtime["plans"]:
            writer.writerow([r[k] for k in keys])
    for key, r in report["tables"].items():
        print(
            key,
            f"{r['total_bytes'] / 2**30:.2f} GiB",
            f"PPL {r['perplexity']:.4f}",
            r["top1_changes"],
            "changed",
            r["top1_correct"],
            "correct",
        )


def main():
    q3 = DATA / "engram-q3.csv"
    iq2 = DATA / "engram-iq2.csv"
    runtime = json.loads((DATA / "engram-runtime.json").read_bytes())
    compact = json.loads((DATA / "engram-iq2-runtime.json").read_bytes())
    if (
        compact["release"] != "b13638"
        or any(compact[k] != runtime[k] for k in ("cli", "lib", "fit"))
        or compact["run"]["flags"] != runtime["runs"]["PTQ1_0"]["flags"]
        or compact["run"]["question"] != runtime["runs"]["PTQ1_0"]["question"]
        or set(compact["sha256"].values()) != {IQ2_SHA, IQ2_TABLES["PTQ1_0"][1]}
    ):
        raise ValueError("Build, chat settings or IQ2 pair changed")

    def identities(path):
        with path.open() as stream:
            return sorted(
                (row["window"], row["start"], row["input_sha256"])
                for row in csv.DictReader(stream)
                if row["table"] == "IQ4_NL"
            )

    if identities(iq2) != identities(q3):
        raise ValueError("Different token inputs across first shards")
    compact["runs"] = {"PTQ1_0": compact["run"]}
    build(
        "UD-Q3_K_XL",
        FIRST_SHA,
        FIRST_BYTES,
        TABLES,
        q3,
        runtime,
        OUT / "results.json",
        DATA / "engram-plans.csv",
    )
    build(
        "UD-IQ2_XXS",
        IQ2_SHA,
        IQ2_BYTES,
        IQ2_TABLES,
        iq2,
        compact,
        OUT / "iq2.json",
        DATA / "engram-iq2-plans.csv",
    )


if __name__ == "__main__":
    main()
