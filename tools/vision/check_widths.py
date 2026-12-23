"""Read the actual llama.cpp embedding widths for each text file set and vision file."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

from collect_projectors import INPUTS, WORK, collect, sidecars

HERE = WORK / "vision"
QWEN = "unsloth/Qwen4-35B-A3B-GGUF"
PADDED = "84d7ea5a31ad9db1295e4d0a3034d199c35f0c883f88948f96d4a127d2d1399c"


def width(mode, path):
    cmd = collect.command(mode, path)
    cmd[cmd.index(str(collect.PLANNER))] = HERE / "width"
    result = subprocess.run(cmd, capture_output=True, check=True, timeout=100)
    value = int(result.stdout)
    if value <= 0:
        raise ValueError("Invalid embedding size")
    return value


def build_id(build):
    key = "|".join(f["sha256"] for f in build["files"])
    return hashlib.sha256(key.encode()).hexdigest()


def measure(source, build, mode):
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        path = collect.prepare(source, build, Path(tmp))
        return width(mode, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "widths.json")
    args = parser.parse_args()
    jobs = sidecars()
    expected = {s["repo"] for s, _ in jobs}
    index = json.loads(INPUTS.read_bytes())
    signature = hashlib.sha256()
    for path in (HERE / "width", INPUTS, Path(__file__)):
        signature.update(path.read_bytes())
    cache = {"signature": signature.hexdigest(), "text": {}, "vision": {}}
    if args.output.exists():
        previous = json.loads(args.output.read_bytes())
        if previous["signature"] == cache["signature"]:
            cache = previous

    def save():
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(cache, indent=2, sort_keys=True) + "\n")
        tmp.replace(args.output)

    with (HERE / "q8.gguf").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != PADDED:
            raise ValueError("Unexpected padded Q8 file")
    cache["vision"][PADDED] = width("vision", HERE / "q8.gguf")
    for source, part in jobs:
        key = part["sha256"]
        if key not in cache["vision"]:
            cache["vision"][key] = measure(source, {"files": [part]}, "vision")
    save()
    print("Distinct vision files", len(cache["vision"]), flush=True)
    completed = 0
    for source in index["sources"]:
        repo = source["repo"]
        if repo not in expected:
            continue
        widths = {cache["vision"][p["sha256"]] for s, p in jobs if s["repo"] == repo}
        if repo == QWEN:
            widths.add(cache["vision"][PADDED])
        for build in source["variants"]:
            key = build_id(build)
            if key not in cache["text"]:
                cache["text"][key] = measure(source, build, "text")
            widths.add(cache["text"][key])
            completed += 1
        save()
        if len(widths) != 1:
            raise ValueError(f"Width mismatch in {repo} {widths}")
        print(repo, "width", widths.pop(), "builds so far", completed, flush=True)
    print("Distinct text builds", len(cache["text"]), flush=True)


if __name__ == "__main__":
    main()
