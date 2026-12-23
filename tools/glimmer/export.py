"""Export the Glimmer browser data and every text-only and paired draft measurement."""

import csv
import hashlib
import json
from pathlib import Path

from measure import (
    DRAFT,
    LENGTHS,
    MODES,
    QUANTS,
    WORK,
    check,
    parse,
    record_path,
    unique,
)
from vision import CAPS, LOCAL, pinned

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs/muse-glimmer"
SEE = "paulccg/Muse-Glimmer-1.5-30B-mmproj-GGUF"
REVISION = "ce2abee3e0165d1fe48ec8925582f4813790cdad"
LABEL = {
    "int4": "Meta INT4",
    "bf16": "Unsloth BF16",
    "q4": "Unsloth Q4_K_M",
    "q8": "ggml-org Q8_0",
    "compact": "Compact",
    "wide": "Wide",
}


def vision():
    with (WORK / "vision.csv").open() as stream:
        measured = list(csv.DictReader(stream))
    data = {}
    files = dict(pinned())
    for name, digest in LOCAL.items():
        files[name] = {
            "repo": SEE,
            "revision": REVISION,
            "path": f"mmproj-Muse-Glimmer-1.5-30B-{name.title()}-IQ4_XS.gguf",
            "sha256": digest,
        }
    for key, source in files.items():
        rows = [r for r in measured if r["variant"] == key]
        check(len(rows) == len(CAPS) + 1, "caps")
        totals = {int(r["limit"]): int(r["total"]) for r in rows}
        check(totals.keys() == {0, *CAPS} and totals.pop(0) == totals[1024], "default")
        weights = int(rows[0]["weights"])
        size = int(rows[0]["file_bytes"])
        if "bytes" in source:
            check(source["bytes"] == size, "file size")
        for r in rows:
            check(
                weights == int(r["weights"]) == int(r["total"]) - int(r["scratch"]),
                "buffers",
            )
            check(
                size == int(r["file_bytes"])
                and int(r["image_tokens"]) == (int(r["limit"]) or 1024),
                "file",
            )
        data[key] = {
            **{name: source[name] for name in ("repo", "revision", "path", "sha256")},
            "name": LABEL[key],
            "bytes": size,
            "weights": weights,
            "total": totals,
        }
    return data


def main():
    models = unique()
    check(len(models) == 59, "build count")
    rows = []
    shared = {}
    for i, build in enumerate(models):
        measured = parse(record_path(build).read_text())
        first = next(iter(measured.values()))
        build.update(model=first["model"], repacked=first["repacked"])
        for (k, v, tokens, mode), count in measured.items():
            entry = {
                "repo": build["repo"],
                "revision": build["revision"],
                "quant": build["quant"],
                "k": k,
                "v": v,
                "tokens": tokens,
                "mode": mode,
                **count,
            }
            rows.append(entry)
            # All 59 use the same structure. Check this before factoring out the weights.
            fields = (
                "context",
                "compute",
                "draft_model",
                "draft_context",
                "draft_compute",
                "draft_repacked",
                "shared",
            )
            values = {f: count[f] for f in fields}
            values["extra"] = count["total"] - count["model"]
            key = f"{k}/{v}" if k != v else k
            slot = shared.setdefault(mode, {}).setdefault(key, {})
            if i == 0:
                slot[tokens] = values
            else:
                check(slot[tokens] == values, "profiles differ")
    check(len(rows) == 7080 and set(shared) == set(MODES), "settings")
    target = ROOT / "data/glimmer-plans.csv"
    with target.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    pack = ROOT / "dist/which-gguf-glimmer.pyz"
    data = {
        "schema": 1,
        "engine": "b13638",
        "date": "2026-12-23",
        "lengths": LENGTHS,
        "caches": [k if k == v else f"{k}/{v}" for k, v in QUANTS],
        "caps": CAPS,
        "builds": models,
        "draft": DRAFT,
        "vision": vision(),
        "plans": shared,
        "device": {
            "bytes": pack.stat().st_size,
            "sha256": hashlib.sha256(pack.read_bytes()).hexdigest(),
        },
    }
    PAGE.mkdir(exist_ok=True)
    (PAGE / "plans.json").write_text(json.dumps(data, separators=(",", ":")) + "\n")
    (ROOT / "data/glimmer-vision.csv").write_bytes((WORK / "vision.csv").read_bytes())
    print(len(rows), "text and draft plans,", len(data["vision"]), "vision files")


if __name__ == "__main__":
    main()
