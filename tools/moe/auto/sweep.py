"""Compare the server's automatic fit with b13638 llama-fit-params on software Vulkan.

Run from a project checkout with the companion kit and the official Vulkan
release. Each measurement uses temporary sparse files with dummy vocabularies.
Free device memory changes during the run, so repeat runs can pick different
sizes. These are checks of the tools, not recommendations for a graphics card.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import compare
import measure


def columns(plan):
    return [row[:3] for row in compare.breakdown(plan)]


def independent(binary, flags, env, tmp):
    # The text rows are written synchronously, including extra CPU buffers.
    out = subprocess.run(
        [binary, "--fit-print", "on", *flags],
        cwd=tmp,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=120,
        check=True,
    )
    rows = []
    for line in out.stdout.decode().splitlines():
        parts = line.split()
        if len(parts) == 4 and all(k.isdigit() for k in parts[1:]):
            rows.append([int(k) for k in parts[1:]])
    compare.must(len(rows) >= 2, "Missing rows")
    return rows


def trial(model, tmp, program, auto, arch):
    opts = SimpleNamespace(
        kv="q8_0", device="Vulkan0", reserve=256, threads=2, cpu_moe=True
    )
    ubatch = auto.fixed_ubatch(arch, opts.device, None)
    report = auto.run(tmp, model, opts, 8192, ubatch)
    compare.must(report["software"], "Select Mesa lavapipe with VK_ICD_FILENAMES")
    env = auto.environment(tmp, 2)
    args = [
        "--offline",
        "--log-jsonl",
        "-dev",
        "Vulkan0",
        "-m",
        model.name,
        "-ngl",
        "all",
        "-np",
        "1",
        "-c",
        "8192",
        "--fit",
        "off",
        "--fit-target",
        "256",
        "-fa",
        "on",
        "--no-repack",
        "-ctk",
        "q8_0",
        "-ctv",
        "q8_0",
        "-t",
        "2",
        "-tb",
        "2",
        "--cpu-moe",
    ]
    keep = ["-ub", str(ubatch)] if ubatch else []
    base = independent(program, [*args, *keep, "--moe-cache-fit"], env, tmp)
    record = {"fixed_ubatch": ubatch, "probe": report, "standalone_auto_flag_mib": base}
    after = report["after"]
    if report["status"] == "picked":
        size = after["cache_bytes"] // 2**20
        flags = [
            "--moe-cache-mib",
            str(size),
            "--moe-cache-cpu-share",
            "0.00",
            "-lm",
            after["load_mode"],
            "-b",
            str(after["batch"]),
            "-ub",
            str(after["ubatch"]),
        ]
        record["standalone_explicit_mib"] = independent(
            program, [*args, *flags], env, tmp
        )
    return record


def sweep(kit, binary, out, sample):
    sys.path.insert(0, str(kit))
    import auto

    wanted = measure.read_builds()
    items, data = measure.templates(wanted)
    compare.must(
        set(wanted) == {r + ":" + q for r, q in auto.builds().values()},
        "Manifest differs",
    )
    for n, h in compare.RELEASE.items():
        if "fit-params" in n:
            compare.must(
                auto.digest(binary / n) == h,
                "Use the official Linux x64 Vulkan release",
            )
    out.mkdir(parents=True, exist_ok=True)
    chosen = set()
    with tempfile.TemporaryDirectory(prefix="expert-sweep-") as work:
        tmp = Path(work).resolve()
        auto.prepare_runtime(binary, "Vulkan0", tmp)
        for i, key in enumerate(sorted(wanted)):
            item = items[key]
            if sample and item["architecture"] in chosen:
                continue
            chosen.add(item["architecture"])
            dest = out / f"{i:04d}.json"
            if dest.exists():
                compare.must(
                    json.loads(dest.read_bytes())["build"] == key, "Stale output folder"
                )
                continue
            compare.must(
                shutil.disk_usage(tmp).free > 512 * 2**20,
                "Allow space for temporary files",
            )
            payload = {
                "build": key,
                "revision": item["revision"],
                "arch": item["architecture"],
            }
            with tempfile.TemporaryDirectory(dir=tmp) as sub:
                # The companion reads only sizing*.gguf in its own working directory.
                model = auto.planner.prepare(Path(sub), item, data)
                compare.must(
                    auto.planner.has_experts(
                        {p["template"]: data[p["template"]] for p in item["parts"]}
                    ),
                    "No experts",
                )
                files = list(Path(sub).glob("*.gguf"))
                try:
                    for part in files:
                        (tmp / part.name).symlink_to(part)
                    payload.update(
                        trial(
                            model,
                            tmp,
                            binary / "llama-fit-params",
                            auto,
                            item["architecture"],
                        )
                    )
                except subprocess.TimeoutExpired:
                    payload.update(error="timeout")
                except subprocess.CalledProcessError as e:
                    payload.update(error=f"standalone exit {e.returncode}")
                except ValueError as e:
                    if "lavapipe" in str(e):
                        raise
                    payload.update(error=str(e)[:160])
                finally:
                    for part in files:
                        (tmp / part.name).unlink(missing_ok=True)
            with dest.open("x") as f:
                json.dump(payload, f, sort_keys=True, separators=(",", ":"))
                f.write("\n")
            probe = payload.get("probe")
            if probe is None:
                print(i, key, payload["error"], flush=True)
            else:
                print(
                    i,
                    key,
                    probe["status"],
                    "flag matches before",
                    columns(probe["before"]) == payload["standalone_auto_flag_mib"],
                    "explicit matches after",
                    columns(probe["after"])
                    == payload.get("standalone_explicit_mib", columns(probe["after"])),
                    flush=True,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit", type=Path)
    parser.add_argument("bin", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--all",
        action="store_true",
        help="test every build instead of one per architecture",
    )
    a = parser.parse_args()
    sweep(a.kit.resolve(strict=True), a.bin.resolve(strict=True), a.output, not a.all)


if __name__ == "__main__":
    main()
