"""Measure Glimmer CPU buffer plans using pinned GGUF headers and empty payloads."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import collect

HERE = Path(__file__).resolve().parent

WORK = collect.WORK / "glimmer"
BINARY = WORK / "context"
QUANTS = [("f16", "f16"), ("q8_0", "q8_0"), ("q8_0", "q4_0"), ("q4_0", "q4_0")]
MODES = ("fit", "server", "dflash2")
LENGTHS = [2**n for n in range(11, 21)]
PUBLISHERS = json.loads((HERE / "publishers.json").read_text())
DRAFT = {
    **PUBLISHERS[0],
    "path": "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
    "bytes": 1883980192,
    "sha256": "f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2",
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def builds():
    for source in PUBLISHERS:
        for item in collect.variants(collect.manifest(source)):
            # Exclude experiments and alternate comparison files with compound suffixes.
            if source["repo"].startswith("AtomicChat/") and item["files"][0][
                "path"
            ] != (f"Muse-Glimmer-1.5-30B-{item['quant']}.gguf"):
                continue
            yield {**source, **item}


def unique():
    seen = {}
    for build in builds():
        key = tuple(f["sha256"] for f in build["files"])
        if key in seen:
            seen[key].setdefault("mirrors", []).append(build)
        else:
            seen[key] = build
    return list(seen.values())


def record_path(build):
    key = "|".join(f["sha256"] for f in build["files"])
    return WORK / "raw" / (hashlib.sha256(key.encode()).hexdigest() + ".csv")


def parse(raw):
    result = {}
    for row in csv.DictReader(io.StringIO(raw)):
        k, v, n, mode = (
            row.pop("k"),
            row.pop("v"),
            int(row.pop("tokens")),
            row.pop("mode"),
        )
        key = (k, v, n, mode)
        check(key not in result, "duplicate setting")
        data = {field: int(value) for field, value in row.items()}
        check(all(value >= 0 for value in data.values()), "negative count")
        check(data["model"] > data["repacked"], "invalid weights")
        check(data["shared"] in (0, 1), "invalid compute sharing")
        draft = mode == "dflash2"
        for field in ("model", "context", "compute"):
            check(data[field] > 0 and (data["draft_" + field] > 0) == draft, field)
        total = sum(
            data[f]
            for f in (
                "model",
                "context",
                "compute",
                "draft_model",
                "draft_context",
                "draft_compute",
            )
        )
        if data["shared"]:
            total -= min(data["compute"], data["draft_compute"])
        check(data["total"] == total, "inconsistent total")
        result[key] = data
    check(
        result.keys()
        == {(k, v, n, mode) for k, v in QUANTS for n in LENGTHS for mode in MODES},
        "missing setting",
    )
    for field in ("model", "repacked"):
        check(len({row[field] for row in result.values()}) == 1, "weight size varies")
    return result


def measure(build, draft):
    record = record_path(build)
    if record.is_file():
        return parse(record.read_text())
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        target = collect.prepare(build, build, Path(tmp))
        cmd = [
            "prlimit",
            "--as=4294967296",
            "--cpu=180",
            "--core=0",
            "--",
            BINARY,
            target,
            draft,
        ]
        result = subprocess.run(
            cmd, stdout=subprocess.PIPE, text=True, timeout=600, check=True
        )
    data = parse(result.stdout)
    scratch = record.with_suffix(".partial")
    scratch.write_text(result.stdout)
    scratch.replace(record)
    return data


def main():
    (WORK / "raw").mkdir(parents=True, exist_ok=True)
    (collect.WORK / "headers").mkdir(exist_ok=True)
    (collect.WORK / "inventory").mkdir(exist_ok=True)
    # A fresh working directory is required after a change of compiler, backend or settings.
    signature = hashlib.sha256()
    for path in (BINARY, HERE / "publishers.json", HERE / "context.cpp"):
        signature.update(path.read_bytes())
    signature.update(os.environ.get("GGML_BACKEND_PATH", "").encode())
    stamp = WORK / "raw/signature"
    if stamp.exists():
        check(stamp.read_text() == signature.hexdigest(), "use an empty raw directory")
    else:
        stamp.write_text(signature.hexdigest())
    models = unique()
    check(len(models) == 59, "unexpected model list")
    files = collect.manifest(DRAFT)
    (entry,) = [f for f in files if f["rfilename"] == DRAFT["path"]]
    check(
        entry["size"] == DRAFT["bytes"] and entry["lfs"]["sha256"] == DRAFT["sha256"],
        "draft",
    )
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        draft = collect.prepare(DRAFT, {"files": [DRAFT]}, Path(tmp))
        for index, build in enumerate(models, start=1):
            values = measure(build, draft)
            print(
                index,
                build["repo"].split("/")[0],
                build["quant"],
                len(values),
                flush=True,
            )


if __name__ == "__main__":
    main()
