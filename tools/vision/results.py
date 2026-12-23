"""Recompute the image feature summary and paired ChartQA counts from public CSVs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data"
ENCODERS = (
    "Padded BF16",
    "ggml-org Q8_0",
    "Padded Q8_0",
    "Padded Q5 mix",
    "Padded Q4 mix",
)
VARIANTS = ("bf16", "standard", "padded")


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def flag(value):
    return {"True": True, "False": False}[value]


def paired(rows, key, variant, variants, same, size):
    groups = defaultdict(dict)
    for row in rows:
        group = groups[row[key]]
        if row[variant] in group:
            raise ValueError(f"Duplicate {key} or {variant} entry")
        group[row[variant]] = row
    if len(groups) != size:
        raise ValueError(f"Expected {size} matched groups")
    for group in groups.values():
        if set(group) != set(variants):
            raise ValueError("Incomplete pairing")
        for field in same:
            if len({r[field] for r in group.values()}) != 1:
                raise ValueError(f"The inputs differ in {field}")
    return list(groups.values())


def features(rows):
    groups = paired(
        rows,
        "image",
        "projector",
        ENCODERS,
        ["width", "height", "rgb_sha256", "image_tokens"],
        12,
    )
    result = {}
    for name in ENCODERS:
        selected = [g[name] for g in groups]
        (size,) = {int(r["file_bytes"]) for r in selected}
        (sha,) = {r["projector_sha256"] for r in selected}
        if not re.fullmatch("[a-f0-9]{64}", sha):
            raise ValueError("Invalid projector digest")
        for row in selected:
            cos = [float(row[k]) for k in ("mean_cosine", "p05_cosine", "min_cosine")]
            if (
                not all(-1.000001 <= c <= 1.000001 for c in cos)
                or int(row["image_tokens"]) <= 0
            ):
                raise ValueError("Invalid image feature measurement")
            error = float(row["relative_l2"])
            if (
                not math.isfinite(error)
                or error < 0
                or (flag(row["byte_identical"]) and error != 0)
            ):
                raise ValueError("Invalid feature error")
        result[name] = {
            "bytes": size,
            "images": len(selected),
            "identical_images": sum(flag(r["byte_identical"]) for r in selected),
            "tokens": sum(int(r["image_tokens"]) for r in selected),
            # Take an unweighted mean of image means. A large image gets one vote.
            "mean_cosine": statistics.fmean(float(r["mean_cosine"]) for r in selected),
            "min_token_cosine": min(float(r["min_cosine"]) for r in selected),
            "mean_relative_l2": statistics.fmean(
                float(r["relative_l2"]) for r in selected
            ),
        }
    return result


def compare(groups, name):
    base = [g["bf16"] for g in groups]
    rows = [g[name] for g in groups]
    result = {
        "questions": len(rows),
        "charts": len({r["image_sha256"] for r in rows}),
        "changed": sum(not flag(r["matches_bf16"]) for r in rows),
        "length_limit": sum(flag(r["length_limit"]) for r in rows),
    }
    for field in ("exact", "relaxed"):
        counts = {"kept_correct": 0, "lost": 0, "gained": 0, "both_wrong": 0}
        for ref, r in zip(base, rows, strict=True):
            left, right = flag(ref[field]), flag(r[field])
            if flag(r["matches_bf16"]) and left != right:
                raise ValueError("Identical answers have different scores")
            which = ("both_wrong", "gained", "lost", "kept_correct")[2 * left + right]
            counts[which] += 1
        counts["correct"] = counts["kept_correct"] + counts["gained"]
        result[field] = counts
    return result


def answers(rows):
    groups = paired(
        rows,
        "row",
        "variant",
        VARIANTS,
        ["group", "image_sha256", "prompt_tokens"],
        100,
    )
    for r in rows:
        if (
            not re.fullmatch("[a-f0-9]{64}", r["image_sha256"])
            or not 0 <= int(r["row"]) < 2500
        ):
            raise ValueError("Invalid ChartQA row")
        if (r["variant"] == "bf16" and not flag(r["matches_bf16"])) or (
            flag(r["exact"]) and not flag(r["relaxed"])
        ):
            raise ValueError("Inconsistent match flags")
    result = {}
    for name in ("all", "human", "machine"):
        selected = [g for g in groups if name == "all" or g["bf16"]["group"] == name]
        if len(selected) != (100 if name == "all" else 50):
            raise ValueError("Unexpected group size")
        result[name] = {variant: compare(selected, variant) for variant in VARIANTS}
    return result


def question_view(rows, chartqa, followup):
    """Keep only the scores and change flags needed for the interactive comparison."""
    data = json.loads(followup.read_text())
    if data["chartqa_sha256"] != hashlib.sha256(chartqa.read_bytes()).hexdigest():
        raise ValueError("The follow-up used a different CSV")
    different = set(data["different_q8_rows"])
    ids = {int(r["row"]) for r in rows}
    if data["questions"] != len(ids) or not different <= ids:
        raise ValueError("Unmatched follow-up rows")
    groups = paired(
        rows,
        "row",
        "variant",
        VARIANTS,
        ["group", "image_sha256", "prompt_tokens"],
        100,
    )
    questions = []
    for group in groups:
        question = {"row": int(group["bf16"]["row"]), "group": group["bf16"]["group"]}
        for variant in VARIANTS:
            row = group[variant]
            question[variant] = {
                "score": int(flag(row["exact"])) + int(flag(row["relaxed"])),
                "changed": not flag(row["matches_bf16"]),
            }
        a, b = question["standard"], question["padded"]
        question["agree"] = question["row"] not in different
        if (question["agree"] and a != b) or (
            not question["agree"] and not (a["changed"] or b["changed"])
        ):
            raise ValueError("Inconsistent Q8 comparisons")
        questions.append(question)
    return questions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features", type=Path, default=DATA / "qwen4-vision-features.csv"
    )
    parser.add_argument(
        "--chartqa", type=Path, help="Include the paired chart answer CSV"
    )
    parser.add_argument("--view", type=Path, help="Write the interactive chart data")
    parser.add_argument("--followup", type=Path, default=DATA / "qwen4-chartqa-q8.json")
    args = parser.parse_args()
    if args.view and not args.chartqa:
        parser.error("--view requires --chartqa")
    result = {"features": features(read(args.features))}
    if args.chartqa:
        rows = read(args.chartqa)
        result["chartqa"] = answers(rows)
        if args.view:
            view = question_view(rows, args.chartqa, args.followup)
            args.view.write_text(json.dumps(view, separators=(",", ":")) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
