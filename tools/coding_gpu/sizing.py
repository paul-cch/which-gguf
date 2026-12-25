"""Make small structural GGUFs for the coding board and check each CPU plan."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from collect import WORK, command, parse_plan  # noqa: E402
from templates import pack, template  # noqa: E402

from which_gguf_device import sparse  # noqa: E402

INDEX = ROOT / "docs/coding-models/plans.json"


def files(folder, build, data):
    """Preserve numbered backbone splits. Load external tables by a second path."""
    inputs = []
    count = len(build["parts"]) - int("ple" in build)
    for i, part in enumerate(build["parts"], 1):
        suffix = f"-{i:05d}-of-{count:05d}" if count > 1 else ""
        if i > count:
            suffix = "-table"
        file = folder / ("sizing" + suffix + ".gguf")
        raw = data[part["template"]]
        if len(raw) != part["header_bytes"] or hashlib.sha256(raw).hexdigest() != part["template"]:
            raise ValueError("Check sizing data")
        sparse(file, raw, part["payload_bytes"])
        if i == 1 or i > count:
            inputs.append(file)
    return inputs


def check(build, paths):
    parts = build["parts"]
    identity = "|".join(f["sha256"] for f in parts)
    digest = hashlib.sha256(identity.encode()).hexdigest()
    original = json.loads((WORK / "plans" / (digest + ".json")).read_text())
    data = {part["template"]: paths[part["template"]].read_bytes() for part in parts}
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        args = files(Path(tmp), build, data)
        if "ple" in build:
            args.insert(0, "--ple")
        p = subprocess.run(
            command(*args), capture_output=True, timeout=90, check=True, text=True,
            env={**os.environ, "OMP_NUM_THREADS": "1"},
        )
    if parse_plan(p.stdout) != original:
        raise ValueError("CPU plan changed for " + build["repo"] + ":" + build["quant"])
    return len(original["plans"])


def create(index, folder):
    builds, rows = [], []
    metadata, paths = {}, {}
    for source in index["sources"]:
        for v in source["variants"]:
            parts = []
            for f in v["files"]:
                if f["sha256"] not in metadata:
                    path, info = template(f, folder)
                    metadata[f["sha256"]] = info
                    paths[info["template"]] = path
                parts.append({**f, **metadata[f["sha256"]]})
            item = {
                "repo": source["repo"], "revision": source["revision"], "quant": v["quant"],
                "layers": v["layers"], "architecture": v["architecture"], "limit": v["context_limit"],
                "parts": parts,
            }
            if v.get("ple") or "local_name" in parts[-1]:
                item["ple"] = parts[-1]["path"]
            n = check(item, paths)
            builds.append(item)
            rows.append([item["repo"], item["quant"], n, "|".join(p["template"] for p in parts)])
    return builds, paths, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    index = json.loads(INDEX.read_bytes())
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        builds, paths, rows = create(index, Path(tmp))
        pack(index, builds, paths, args.out / "coding-templates.tar.xz")
        with (args.out / "coding-template-checks.csv").open("w", newline="") as stream:
            out = csv.writer(stream, lineterminator="\n")
            out.writerow(["repo_id", "quant", "matching_plans", "template_sha256s"])
            out.writerows(rows)


if __name__ == "__main__":
    main()
