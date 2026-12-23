"""Re-plan Gemma text buffers for image chunks that must fit in one microbatch."""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from collect_projectors import INPUTS, WORK, collect


def measure(path, planner, size, build):
    args = ["--ubatch", size, path] if size > 128 else [path]
    command = collect.command(*args)
    command[command.index(str(collect.PLANNER))] = str(planner)
    output = subprocess.run(
        command, check=True, capture_output=True, timeout=100, text=True
    )
    parsed = collect.parse_plan(output.stdout)
    if any(
        parsed[k] != build[k]
        for k in ("architecture", "layers", "context_limit", "parameters")
    ):
        raise ValueError("Text metadata drift")
    rows = {}
    for kv, context, model, state, compute, repack in parsed["plans"]:
        if model != build["model_bytes"] or repack != build["repacked_bytes"]:
            raise ValueError("Text allocation changed with batch size")
        rows.setdefault(kv, {})[str(context)] = [state, compute]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--planner", type=Path, default=collect.PLANNER)
    parser.add_argument(
        "--projectors", type=Path, default=WORK / "vision" / "projectors.json"
    )
    parser.add_argument("--output", type=Path, default=WORK / "vision" / "batches.json")
    args = parser.parse_args()
    data = json.loads(INPUTS.read_text())
    projectors = json.loads(args.projectors.read_text())
    needed = {p["repo"] for p in projectors if p["non_causal"]}
    profiles = {}
    builds = counts = 0
    for source in data["sources"]:
        if source["repo"] not in needed:
            continue
        for b in source["variants"]:
            if b["architecture"] not in ("gemma3", "gemma4"):
                raise ValueError("Check batch limits for new architecture")
            size_set = (
                (128, 512) if b["architecture"] == "gemma3" else (128, 512, 1024, 2048)
            )
            current = {}
            with tempfile.TemporaryDirectory(dir=WORK) as tmp:
                path = collect.prepare(source, b, Path(tmp))
                for size in size_set:
                    rows = measure(path, args.planner, size, b)
                    if size == 128:
                        if rows != data["profiles"][b["profile"]]:
                            raise ValueError("Original plan changed")
                        continue
                    current[str(size)] = rows
                    counts += sum(map(len, rows.values()))
            if profiles.setdefault(b["profile"], current) != current:
                raise ValueError("Builds with matching base plans diverged")
            builds += 1
        print(source["repo"], "checked", builds, "builds", flush=True)
    print("New plans", counts, "distinct profiles", len(profiles))
    args.output.write_text(json.dumps(profiles, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
