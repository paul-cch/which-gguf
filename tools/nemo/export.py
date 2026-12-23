"""Reconcile Nano plans with the core MTP sample and export the browser and dataset files."""

from __future__ import annotations

import argparse
import csv
import gzip
import itertools
import json
import math
import re
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WEB = ROOT / "docs/mistral-5-nano"
DATA = ROOT / "data"
WINDOWS = [2**n for n in range(11, 21)]
CACHES = ["f16", "q8_0", "q4_0"]
DRAFT = [1, 2, 4, 8]
CAPS = [0, 128, 256, 512, 1024, 2048]
TEXT = {
    "repo_id",
    "revision",
    "quant",
    "kv_type",
    "block",
    "mode",
    "draft",
    "sha256",
    "path",
}
COLUMNS = [
    "model_bytes",
    "target_context_bytes",
    "target_compute_bytes",
    "draft_model_bytes",
    "draft_context_bytes",
    "draft_compute_bytes",
    "shared_compute_bytes",
    "total_bytes",
]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    with path.open(newline="") as stream:
        return [
            {key: value if key in TEXT else int(value) for key, value in raw.items()}
            for raw in csv.DictReader(stream)
        ]


def key(r):
    return r["repo_id"], r["revision"], r["quant"]


def match_mtp(rows):
    index = {
        (*key(r), r["draft"], r["kv_type"], r["context_tokens"], r["draft_max"]): r
        for r in rows
    }
    require(len(index) == len(rows), "Repeated plan")
    checked = 0
    with gzip.open(DATA / "mtp-plans.csv.gz", "rt", newline="") as stream:
        for older in csv.DictReader(stream):
            if older["architecture"] != "nemochonk":
                continue
            n = int(older["draft_max"])
            v = index[
                (
                    *key(older),
                    older["draft_file"] if n else "",
                    older["kv_type"],
                    int(older["context_tokens"]),
                    n,
                )
            ]
            require(
                all(v[col] == int(older[col]) for col in (*COLUMNS, "rollback_rows"))
                and v["shared_kv"] == int(older["shared_kv"] == "True"),
                "Conflicting MTP measurements",
            )
            checked += 1
    require(checked == 1680, "Previous sample incomplete")
    print("Matched", checked, "plans through 256K in the v1.5 MTP sample")


def pack_text(rows, sources):
    groups = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        mode = r["mode"]
        active = mode != "off"
        require(
            mode in ("off", "embedded", "separate")
            and (r["draft_max"] in DRAFT if active else r["draft_max"] == 0)
            and r["rollback_rows"] == r["draft_max"]
            and ((r["block"] == "embedded") == (mode == "embedded") or not active)
            and bool(r["draft"]) == (mode == "separate")
            and bool(r["draft_model_bytes"]) == (mode == "separate")
            and bool(r["draft_compute_bytes"]) == active
            and not r["shared_kv"],
            "Unexpected draft setting",
        )
        item = [r[c] for c in COLUMNS]
        require(
            all(x >= 0 for x in item)
            and item[0]
            and item[1]
            and item[2]
            and item[6] == min(item[2], item[5])
            and item[7] == sum(item[:6]) - item[6],
            "Unexpected memory breakdown",
        )
        group = groups[key(r)][mode, r["draft"]]
        point = r["kv_type"], r["context_tokens"], r["draft_max"]
        require(point not in group, "Repeated plan")
        group[point] = item
    by_id = {}
    profiles = []
    for src in sources:
        for v in src["variants"]:
            id_ = src["repo"], src["revision"], v["quant"]
            if src["repo"].startswith("magnitudedev/"):
                require(id_ not in groups, "Magnitude now loads")
                continue
            sets = groups.pop(id_)
            choices = []
            drafts = {d["path"]: d for d in src["drafts"]}
            expected = {("off", "")}
            if ("embedded", "") in sets:
                expected.add(("embedded", ""))
            else:
                expected.update(("separate", path) for path in drafts)
            require(sets.keys() == expected, "Unexpected set of draft options")
            for (mode, draft), points in sets.items():
                axis = list(
                    itertools.product(CACHES, WINDOWS, [0] if mode == "off" else DRAFT)
                )
                require(points.keys() == set(axis), "Missing setting")
                weights = {(x[0], x[3]) for x in points.values()}
                require(len(weights) == 1, "Weight size changed with setting")
                target, extra = weights.pop()
                profile = [points[a][1:3] + points[a][4:7] for a in axis]
                if profile not in profiles:
                    profiles.append(profile)
                choices.append(
                    {
                        "mode": mode,
                        "file": drafts.get(draft),
                        "weights": target,
                        "draftWeights": extra,
                        "profile": profiles.index(profile),
                    }
                )
            require(choices[0]["mode"] == "off", "Baseline must be first")
            by_id[id_] = choices
    require(
        not groups and len(by_id) == 28 and len(rows) == 4200, "Text build coverage"
    )
    builds = json.loads((WEB / "checks.json").read_bytes())["builds"]
    model_rows = [by_id.get((b["repo"], b["revision"], b["quant"]), []) for b in builds]
    print(
        "Text plans",
        len(rows),
        "builds",
        len(by_id),
        "unique context curves",
        len(profiles),
    )
    return {
        "columns": COLUMNS[1:3] + COLUMNS[4:7],
        "windows": WINDOWS,
        "caches": CACHES,
        "limits": DRAFT,
        "models": model_rows,
        "profiles": profiles,
    }


def pack_vision(rows, sources):
    by_file = defaultdict(dict)
    for r in rows:
        require(
            r["image_tokens"] == (r["limit"] or 2116)
            and r["model_bytes"] + r["compute_bytes"] == r["total_bytes"]
            and min(r["model_bytes"], r["compute_bytes"]) > 0,
            "Invalid image plan",
        )
        group = by_file[
            r["repo_id"], r["revision"], r["path"], r["sha256"], r["file_bytes"]
        ]
        require(r["limit"] not in group, "Duplicate image plan")
        group[r["limit"]] = r["total_bytes"]
    images = []
    for src in sources:
        for f in src["vision"]:
            key_ = src["repo"], src["revision"], f["path"], f["sha256"], f["bytes"]
            if src["repo"].startswith("magnitudedev/"):
                continue
            options = by_file.pop(key_)
            require(options.keys() == set(CAPS), "Missing cap")
            images.append(
                {
                    "repo": src["repo"],
                    "revision": src["revision"],
                    **f,
                    "bytesAtLimit": [options[limit] for limit in CAPS],
                }
            )
    require(not by_file and len(images) == 7, "Image coverage")
    print("Image plans", len(rows), "projectors", len(images))
    return {"caps": CAPS, "vision": images}


def add_projector_comparison(plans):
    """Keep the seven original share-link indices stable and append the new file."""
    with (DATA / "nemo-fit-plans.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    with (DATA / "nemo-features.csv").open() as stream:
        features = list(csv.DictReader(stream))
    new = json.loads((HERE / "projector.json").read_bytes())
    require(re.fullmatch("[0-9a-f]{40}", new["revision"]), "Missing Hub revision")
    require(
        len(rows) == 3 * len(CAPS) and len(features) == 56, "Incomplete image study"
    )
    indices = {}
    for role in ("bf16", "q8", "fit"):
        sample = [r for r in rows if r["variant"] == role]
        require([int(r["limit"]) for r in sample] == CAPS, "Missing image limit")
        (sha,) = {r["sha256"] for r in sample}
        (size,) = {int(r["file_bytes"]) for r in sample}
        totals = [int(r["total_bytes"]) for r in sample]
        require(
            all(
                int(r["model_bytes"]) + int(r["compute_bytes"]) == int(r["total_bytes"])
                and int(r["image_tokens"]) == (int(r["limit"]) or 2116)
                for r in sample
            ),
            "Inconsistent projector memory",
        )
        if role == "fit":
            require(
                new["bytes"] == size <= 2**30 and new["sha256"] == sha,
                "Changed mixed file",
            )
            plans["vision"].append({**new, "bytesAtLimit": totals})
        (index,) = [
            i
            for i, f in enumerate(plans["vision"])
            if f["sha256"] == sha and f["bytes"] == size and f["bytesAtLimit"] == totals
        ]
        indices[role] = index

    images = []
    for k in range(0, len(features), 2):
        a, b = features[k : k + 2]
        require(
            (a["variant"], b["variant"]) == ("q8", "fit")
            and all(
                a[key] == b[key]
                for key in ("image", "group", "rgb_sha256", "tokens", "bf16_sha256")
            )
            and 0 < int(a["tokens"]) <= 256,
            "Unpaired images",
        )
        cosines = [float(row["mean_cosine"]) for row in (a, b)]
        require(
            all(math.isfinite(x) and -1 <= x <= 1 for x in cosines), "Invalid cosine"
        )
        images.append(
            {
                "group": a["group"],
                "image": a["image"],
                "patches": int(a["tokens"]),
                "cosines": cosines,
            }
        )
    require(len({i["image"] for i in images}) == 28, "Repeated image")
    require(sum(i["group"] == "ChartQA" for i in images) == 24, "Changed image groups")
    plans["comparison"] = {"indices": indices, "images": images}


def export(rows, name, source):
    import pyarrow as pa
    import pyarrow.parquet as pq

    dest = DATA / f"nemo_{name}.parquet"
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, dest, compression="zstd")
    require(table.equals(pq.read_table(dest)), "Parquet round trip failed")
    copy = DATA / f"nemo-{name}.csv"
    if source.resolve() != copy.resolve():
        copy.write_bytes(source.read_bytes())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--grid", type=Path, default=DATA / "nemo-plans.csv")
    cli.add_argument("--vision", type=Path, default=DATA / "nemo-vision.csv")
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    text = read(args.grid)
    vision = read(args.vision)
    sources = json.loads((HERE / "sources.json").read_bytes())
    match_mtp(text)
    for r in text:
        (src,) = (
            s
            for s in sources
            if s["repo"] == r["repo_id"] and s["revision"] == r["revision"]
        )
        (v,) = (v for v in src["variants"] if v["quant"] == r["quant"])
        require(
            r["file_bytes"] == sum(f["bytes"] for f in v["files"]), "Changed disk size"
        )
    plans = {"schema": 1, **pack_text(text, sources), **pack_vision(vision, sources)}
    add_projector_comparison(plans)
    dest = WEB / "plans.json"
    if args.write:
        export(text, "plans", args.grid)
        export(vision, "vision", args.vision)
        dest.write_text(
            json.dumps(plans, ensure_ascii=False, separators=(",", ":")) + "\n"
        )
    else:
        require(json.loads(dest.read_bytes()) == plans, "Browser data differs")


if __name__ == "__main__":
    main()
