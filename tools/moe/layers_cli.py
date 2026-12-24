"""Check the Qwen4 expert split with the separate llama-fit-params executable."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace

import layers as table

m = table.m
# Two controls, two endpoints, a common 32K setup and a long window.
CASES = (
    ("f16", 2048, 0), ("f16", 2048, 40),
    ("q8_0", 32768, 14), ("q8_0", 32768, 16), ("q8_0", 32768, 18),
    ("q4_0", 131072, 7), ("q4_0", 131072, 40),
    ("f16", 2048, "default"), ("f16", 2048, "cpu-moe"),
)


def capture(binary, model, kv, tokens, setting):
    """Use --no-repack even for the no-override baseline."""
    options = SimpleNamespace(kv=kv, device="Vulkan0", context=tokens,
                              no_kv_offload=False, cpu_moe=False)
    if setting == "default":
        # Probe the official program without an explicit -ncmoe, keeping layout fixed.
        run = m.device.probe(binary, model, options, "all", no_repack=True)
    elif setting == "cpu-moe":
        run = m.device.probe(binary, model, options, "all", 0)
    else:
        run = m.device.probe(binary, model, options, "all", n_cpu_moe=setting)
    rows = run["rows"]
    if [(r["kind"], r["name"]) for r in rows] != [("device", "Vulkan0"), ("host", "Host")]:
        raise ValueError("Check the Vulkan and host rows")
    return [r[k] for r in rows for k in ("model", "context", "compute", "self")]


def compare(report, records):
    if len(records) != len(CASES):
        raise ValueError("Incomplete CLI report")
    for record, (kv, tokens, setting) in zip(records, CASES):
        n = {"default": 0, "cpu-moe": 40}.get(setting, setting)
        if record[:3] != [kv, tokens, setting] or report["plans"][n]["n"] != n:
            raise ValueError("Wrong CLI record")
        row = report["plans"][n]["rows"][table.SETTINGS.index((kv, tokens))]
        expected = []
        for i in (0, 3):
            values = row[i:i + 3]
            expected.extend(x // m.MIB for x in values + [sum(values)])
        if record[3:] != expected:
            raise ValueError(f"{report['build']} {setting} differs from llama-fit-params")


def collect(binary, out, builds):
    items, templates = m.templates(builds)
    out.mkdir(parents=True, exist_ok=True)
    for key in builds:
        path = out / table.filename(key)
        if path.exists():
            continue
        if shutil.disk_usage(out).free < 256 * m.MIB:
            raise OSError("Allow space for headers and reports")
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            model = m.device.prepare(Path(tmp), items[key], templates)
            records = [[*case, *capture(binary, model, *case)] for case in CASES]
        if records[0][3:] != records[-2][3:] or records[1][3:] != records[-1][3:]:
            raise ValueError("Check -ncmoe 0 and 40 against the controls")
        with path.open("x", encoding="utf-8") as file:
            json.dump({"build": key, "records": records}, file, separators=(",", ":"))
        print(key, len(records), "settings", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default=m.device.BINARY)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--build")
    args = parser.parse_args()
    binary = shutil.which(args.binary)
    if not binary:
        parser.error(m.device.USAGE)
    builds = table.selected()
    if args.build:
        if args.build not in builds:
            parser.error("Choose a Qwen4 35B build in data/moe-builds.csv")
        builds = {args.build: builds[args.build]}
    collect(binary, args.out, builds)


if __name__ == "__main__":
    main()
