"""Check the published paired inputs and summarize the three Loyal 6GB conditions."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data"
CSV = DATA / "loyal-6gb-comparison.csv"
OUTPUT = DATA / "loyal-6gb-scores.json"
ORIGINAL = "fd6c4ab8bad7bd626b70c14fe139818b2501c54ced96130672afc01aed8ec079"
FOLDED = "a1affbb388bcb199bb728271bf091f2bc1dba11fe6da183c06ccc01dcb0a3b1f"
PATCHED = "d503a3aa950f37e9040ef4b429ace8422e446a583ef07ba250809c16075f38a8"
STOCK = "416ae1dd1c3fe31d4f9860a3c5507fefd4d8127c57793b331ac6ee3b1add552b"
CONDITIONS = {
    "original": ("patched", ORIGINAL, PATCHED),
    "folded": ("patched", FOLDED, PATCHED),
    "release": ("stock", FOLDED, STOCK),
}


def summarize(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(CONDITIONS) * 8:
        raise ValueError("Incomplete run")
    captures = json.loads((DATA / "loyal-6gb-captures.json").read_text())
    if captures["csv_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError("CSV differs from the verified capture manifest")
    samples, summary = [], {}
    for condition, expected in CONDITIONS.items():
        subset = sorted(
            (r for r in rows if r["condition"] == condition), key=lambda r: int(r["window"])
        )
        if len(subset) != 8:
            raise ValueError("Expected eight windows per condition")
        capture = captures["conditions"][condition]
        signature = capture["signature"]
        if (
            signature["model"] != expected[1]
            or signature["library"] != expected[2]
            or capture["tokens"] != 297193
            or capture["bos"] != 0
            or not re.fullmatch("[0-9a-f]{64}", capture["capture_sha256"])
        ):
            raise ValueError("Unexpected capture")
        for i, row in enumerate(subset):
            sample = (int(row["start"]), row["input_sha256"], row["adds_bos"])
            signature = (row["build"], row["model_sha256"], row["library_sha256"])
            if condition == "original":
                samples.append(sample)
            if (
                int(row["window"]) != i
                or samples[i] != sample
                or signature != expected
                or not re.fullmatch("[0-9a-f]{64}", sample[1])
                or sample[2] != "False"
                or sample[0] != i * capture["tokens"] // 8
                or int(row["input_tokens"]) != 512
                or int(row["predictions"]) != 256
            ):
                raise ValueError("Mismatched inputs, weights or builds")
            correct = int(row["top1_correct"])
            changed = int(row["top1_changes"])
            if not (
                0 <= correct <= 256
                and 0 <= changed <= 256
                and 0 <= float(row["sum_kl_nats"]) < math.inf
                and 0 < float(row["sum_nll_nats"]) < math.inf
            ):
                raise ValueError("Invalid prediction metrics")
        n = sum(int(r["predictions"]) for r in subset)
        loss = math.fsum(float(r["sum_nll_nats"]) for r in subset) / n
        kl = math.fsum(float(r["sum_kl_nats"]) for r in subset) / n
        flips = sum(int(r["top1_changes"]) for r in subset)
        correct = sum(int(r["top1_correct"]) for r in subset)
        if condition == "original" and (kl or flips):
            raise ValueError("Invalid self-comparison")
        if condition != "original" and abs(correct - summary["original"]["top1_correct"]) > flips:
            raise ValueError("Correctness difference exceeds changed choices")
        summary[condition] = {
            "predictions": n,
            "perplexity": math.exp(loss),
            "mean_nll_nats": loss,
            "top1_correct": correct,
            "capture_sha256": capture["capture_sha256"],
            "top1_changes": flips,
            "mean_kl_nats": kl,
        }

    if len({s[1] for s in samples}) != 8:
        raise ValueError("Repeated input")
    if summary["folded"] != summary["release"]:
        raise ValueError("Converted captures differ between these builds")
    return {
        "csv_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "protocol": "f2c4f194f40ac966d1958daf3164d571e97fbb93",
        "conditions": summary,
    }


if __name__ == "__main__":
    result = summarize(CSV)
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for condition, metrics in result["conditions"].items():
        print(condition, metrics)
