"""Plan pinned vision add-ons with llama.cpp's mtmd library, using only GGUF headers."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import collect

ROOT, WORK = collect.ROOT, collect.WORK
BIN = WORK / "vision" / "plan"
CAPS = (0, 256, 512, 1024, 2048)
INPUTS = ROOT / "docs" / "catalog.json"


def sidecars():
    results = []
    for source in json.loads(INPUTS.read_text())["sources"]:
        for f in collect.manifest(source):
            path = f["rfilename"]
            if not (
                re.search("mmproj|projector", path, re.IGNORECASE)
                and path.lower().endswith(".gguf")
            ):
                continue
            sha = f["lfs"]["sha256"]
            if not collect.safe_path(path) or not re.fullmatch("[a-f0-9]{64}", sha):
                raise ValueError("Invalid file path or LFS digest")
            part = {"path": path, "bytes": f["size"], "sha256": sha}
            results.append(
                ({"repo": source["repo"], "revision": source["revision"]}, part)
            )
    return sorted(results, key=lambda x: (x[0]["repo"], x[1]["path"]))


def plan(file, cap):
    cmd = [
        "prlimit",
        "--as=6442450944",
        "--cpu=45",
        "--core=0",
        "--",
        BIN,
        file,
        str(cap),
    ]
    run = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
    if run.returncode:
        return {"error": {4: "no-vision", 5: "no-plan"}.get(run.returncode, "loader")}
    head, *types = run.stdout.strip().splitlines()
    actual, noncausal, audio, generation, weights, total, n = map(int, head.split())
    encodings = {s.split()[0]: int(s.split()[1]) for s in types}
    if not (
        total > weights > 0
        and 0 < sum(encodings.values()) <= file.stat().st_size
        and n > 0
    ):
        raise ValueError("Unexpected memory result")
    return {
        "max_tokens": actual,
        "non_causal": bool(noncausal),
        "audio_in": bool(audio),
        "audio_out": bool(generation),
        "weight_bytes": weights,
        "total_bytes": total,
        "tensors": n,
        "types": encodings,
    }


def measures(file):
    base = plan(file, 0)
    if "error" in base:
        return base
    caps = {}
    for cap in CAPS[1:]:
        result = plan(file, cap)
        if (
            "error" in result
            or result["max_tokens"] != cap
            or cap == base["max_tokens"]
        ):
            continue
        if any(
            result[key] != base[key]
            for key in base
            if key not in {"max_tokens", "total_bytes"}
        ):
            raise ValueError("Inconsistent metadata")
        caps[str(cap)] = result["total_bytes"]
    return {**base, "caps": caps}


def profile(job):
    source, part = job
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        path = collect.prepare(source, {"files": [part]}, Path(tmp))
        if path.stat().st_blocks * 512 > 34 * 2**20:
            raise OSError("Working directory must support sparse files")
        return measures(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--output", type=Path, default=WORK / "vision" / "projectors.json"
    )
    args = parser.parse_args()
    for folder in ("inventory", "headers"):
        (WORK / folder).mkdir(exist_ok=True)
    jobs = sidecars()
    unique = {}
    for source, part in jobs:
        unique.setdefault(part["sha256"], (source, part))
    print(
        len(jobs),
        "files;",
        len(unique),
        "distinct;",
        len({s["repo"] for s, _ in jobs}),
        "repositories",
    )
    results = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, (sha, result) in enumerate(
            zip(unique, pool.map(profile, unique.values()), strict=True), 1
        ):
            results[sha] = result
            if i % 25 == 0:
                print(i, "profiled", flush=True)
    rows = [{**s, **f, **results[f["sha256"]]} for s, f in jobs]
    args.output.write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    print("Successful", sum("error" not in row for row in rows), "of", len(rows))
    print("SHA256", hashlib.sha256(args.output.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
