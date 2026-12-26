"""Replay each selected request twice. Hold all settings except the byte count fixed."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import compare
import measure


def replay(native, env, folder, model, case):
    plan = case["probe"]["after"]
    mib = 2**20
    size = plan["cache_bytes"]
    compare.must(
        plan["cpu_moe"]
        and plan["load_mode"] == "auto"
        and size > 0
        and case["probe"]["software"],
        "Unexpected conditions",
    )
    result = subprocess.run(
        [native, model.name, str(plan["batch"]), str(plan["ubatch"]), str(size)],
        env=env,
        cwd=folder,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=True,
        timeout=140,
    )
    table = [[int(v) for v in line.split()] for line in result.stdout.splitlines()]
    before = [[size, r["model"], r["context"], r["compute"]] for r in plan["rows"]]
    n = len(before)
    compare.must(
        len(table) == 2 * n and table[:n] == before,
        "Full byte count did not reproduce the selected plan",
    )
    after = table[n:]
    compare.must(
        all(r[0] == size // mib * mib and len(r) == 4 for r in after),
        "Different integer budget",
    )
    rounded = [[v // mib for v in r[1:]] for r in after]
    compare.must(
        rounded == case["standalone_explicit_mib"],
        "Whole MiB request did not reproduce standalone plan",
    )
    return {
        "build": case["build"],
        "components": ["model", "context", "compute"],
        "budget_bytes": size,
        "selected_bytes": [r[1:] for r in before],
        "rounded_bytes": [r[1:] for r in after],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "bin", "native", "results", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.kit.resolve(strict=True)))
    import auto

    items, data = measure.templates(measure.read_builds())
    args.output.mkdir(parents=True, exist_ok=True)
    native = args.native.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="expert-round-") as tmp:
        folder = Path(tmp).resolve()
        auto.prepare_runtime(args.bin.resolve(strict=True), "Vulkan0", folder)
        env = auto.environment(folder, 2)
        for src in sorted(args.results.glob("[0-9][0-9][0-9][0-9].json")):
            case = json.loads(src.read_bytes())
            if case.get("probe", {}).get("status") != "picked":
                continue
            item = items[case["build"]]
            compare.must(item["revision"] == case["revision"], "Unknown revision")
            out = args.output / src.name
            if out.exists():
                compare.must(
                    json.loads(out.read_bytes())["build"] == case["build"],
                    "Check output directory",
                )
                continue
            with tempfile.TemporaryDirectory(dir=folder) as work:
                work = Path(work)
                model = auto.planner.prepare(work, item, data)
                for lib in folder.glob("lib*.so"):
                    (work / lib.name).symlink_to(lib.resolve())
                record = replay(native, env, work, model, case)
            with out.open("x") as f:
                json.dump(record, f, separators=(",", ":"))
                f.write("\n")
            print(
                src.stem,
                case["build"],
                "different"
                if record["selected_bytes"] != record["rounded_bytes"]
                else "same",
                flush=True,
            )


if __name__ == "__main__":
    main()
