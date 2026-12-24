"""Verify the paired Pack of Pups measurements and recompute the release summary."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABELS = ("q2_k", "iq2_mix")
PROBES = ("arithmetic", "copy", "french", "json", "weather", "inventory")
SERVER = "70ed81e32ded506c82d4a8681719333684382f4cc65d6d5c8a459663d8871357"
WINDOWS = 16
PREDICTIONS = 256


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def is_hash(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value)


def read_windows(rows, tokens):
    required = {
        "variant",
        "window",
        "start",
        "input_sha256",
        "predictions",
        "sum_kl_nats",
        "sum_nll_nats",
        "top1_changes",
        "top1_correct",
    }
    by_input = {}
    seen = set()
    for r in rows:
        require(set(r) == required, "Unexpected columns")
        variant, i = r["variant"], int(r["window"])
        require(0 <= i < WINDOWS and variant in LABELS, "Unknown window")
        require(int(r["start"]) == i * tokens // WINDOWS, "Unexpected window start")
        sha = r["input_sha256"]
        require(is_hash(sha), "Invalid input digest")
        pair = by_input.setdefault(i, {})
        require(variant not in pair, "Duplicate variant in window")
        if not pair:
            require(sha not in seen, "Repeated sample")
            seen.add(sha)
        else:
            require(sha == next(iter(pair.values()))["sha"], "Unpaired input")
        nll, kl = float(r["sum_nll_nats"]), float(r["sum_kl_nats"])
        changed, correct = int(r["top1_changes"]), int(r["top1_correct"])
        require(
            int(r["predictions"]) == PREDICTIONS
            and 0 <= nll < math.inf
            and 0 <= kl < math.inf
            and 0 <= changed <= PREDICTIONS
            and 0 <= correct <= PREDICTIONS,
            "Invalid score",
        )
        pair[variant] = {
            "sha": sha,
            "nll": nll,
            "kl": kl,
            "changed": changed,
            "correct": correct,
        }
    require(len(by_input) == WINDOWS, "Incomplete sample")
    pairs = [by_input[i] for i in range(WINDOWS)]
    for pair in pairs:
        require(set(pair) == set(LABELS), "Missing pair")
        a, b = [pair[k] for k in LABELS]
        require(
            a["changed"] == b["changed"]
            and abs(a["correct"] - b["correct"]) <= a["changed"]
            and a["correct"] + b["correct"] <= 2 * PREDICTIONS - a["changed"],
            "Inconsistent top choices",
        )
    return pairs


def aggregate(pairs):
    n = len(pairs) * PREDICTIONS
    differences = [
        (r["iq2_mix"]["nll"] - r["q2_k"]["nll"]) / PREDICTIONS for r in pairs
    ]
    by_model = {}
    for model, other in [LABELS, LABELS[::-1]]:
        loss = math.fsum(r[model]["nll"] for r in pairs) / n
        by_model[model] = {
            "mean_nll_nats": loss,
            "perplexity": math.exp(loss),
            "top1_correct": sum(r[model]["correct"] for r in pairs),
            "lower_loss_windows": sum(r[model]["nll"] < r[other]["nll"] for r in pairs),
            "kl_from": other,
            "mean_kl_nats": math.fsum(r[model]["kl"] for r in pairs) / n,
        }
    ratio = math.exp(math.fsum(differences) / len(pairs))
    require(
        math.isclose(
            ratio,
            by_model["iq2_mix"]["perplexity"] / by_model["q2_k"]["perplexity"],
            rel_tol=1e-12,
        ),
        "Inconsistent perplexity ratio",
    )
    return {
        "predictions_per_model": n,
        "windows": len(pairs),
        "tied_windows": differences.count(0),
        "top1_changes": sum(r["iq2_mix"]["changed"] for r in pairs),
        "perplexity_ratio_iq2_over_q2": ratio,
        "window_ratios_iq2_over_q2": [math.exp(d) for d in differences],
        "models": by_model,
    }


def check_chat(chat, signature):
    require(set(chat) == set(LABELS), "Unexpected chat results")
    report = {}
    for variant, sample in chat.items():
        require(
            sample["signature"] == signature, "Different server, manifest or protocol"
        )
        peak, rows = sample["peak_kib"], sample["results"]
        require(type(peak) is int and peak > 0, "Missing server memory")
        require(tuple(r["probe"] for r in rows) == PROBES, "Unexpected chat probes")
        for r in rows:
            expected = "tool_calls" if r["probe"] in PROBES[-2:] else "stop"
            require(
                0 < r["generated"] <= 96
                and 0 < r["prompt_tokens"] <= 1952
                and type(r["matched"]) is bool
                and is_hash(r["response_sha256"])
                and (not r["matched"] or r["finish"] == expected),
                "Invalid chat result",
            )
        report[variant] = {
            "peak_kib": peak,
            "passed": [r["probe"] for r in rows if r["matched"]],
            "failed": [r["probe"] for r in rows if not r["matched"]],
            "length_limited": sum(r["finish"] == "length" for r in rows),
        }
    return report


def summarize(manifest, chat, predictions, tokens):
    require(tokens >= 512 * WINDOWS, "Truncated token stream")
    m = json.loads(manifest.read_bytes())
    require(
        m["parameters"] == 55_518_065_792
        and m["lazy_bytes"] == 4_480_100_352
        and m["base"]["revision"] == "0fd0bfd5114e9bb85a1423a2908c6eac22ccdc66"
        and m["models"]["q2_k"] == json.loads((HERE / "q2-k.json").read_bytes()),
        "Unexpected release inputs",
    )
    signature = {
        "inputs": digest(manifest),
        "source": digest(HERE / "evaluate.py"),
        "server": SERVER,
    }
    checked = check_chat(json.loads(chat.read_bytes()), signature)
    with predictions.open() as stream:
        scores = aggregate(read_windows(csv.DictReader(stream), tokens))
    return {
        "verified": True,
        "manifest_sha256": signature["inputs"],
        "chat_sha256": digest(chat),
        "predictions_sha256": digest(predictions),
        "corpus_tokens": tokens,
        "chat": checked,
        **scores,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("chat", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument(
        "--tokens", type=int, help="Common corpus token count to create a new report"
    )
    args = parser.parse_args()
    saved = None if args.tokens is not None else json.loads(args.results.read_bytes())
    tokens = args.tokens if saved is None else saved["corpus_tokens"]
    data = summarize(args.manifest, args.chat, args.predictions, tokens)
    if saved is None:
        with args.results.open("x") as f:
            json.dump(data, f, sort_keys=True, indent=2, allow_nan=False)
            f.write("\n")
    else:
        require(data == saved, "Published results differ")
    print(
        "Verified",
        data["predictions_per_model"],
        "predictions per model, ratio",
        data["perplexity_ratio_iq2_over_q2"],
    )
    for name in LABELS:
        print(name, data["models"][name], data["chat"][name])


if __name__ == "__main__":
    main()
