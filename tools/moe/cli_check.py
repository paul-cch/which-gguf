"""Run independent checks with the b13638 llama-fit-params executable.

Use one build per repository and three settings per KV type. No model weights
are downloaded. The output folder holds one JSON file per setting.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace

import measure as m

INKLING = "unsloth/Inkling-2-Mini-GGUF:UD-IQ4_XS"


def witnesses(wanted, catalog):
    """Cover every repository, preferring a common 4-bit build."""
    by_repo = defaultdict(list)
    for source in catalog["sources"]:
        for v in source["variants"]:
            key = source["repo"] + ":" + v["quant"]
            if key not in wanted:
                continue
            bits = 8 * sum(f["bytes"] for f in v["files"]) / v["parameters"]
            by_repo[source["repo"]].append((key != INKLING, abs(4.5 - bits), key, v["context_limit"]))
    for _, _, key, limit in (min(by_repo[r]) for r in sorted(by_repo)):
        sizes = m.sizes(wanted[key])
        # Include the 1 GiB request even where some layers may go uncached.
        for kv in m.TYPES:
            yield key, kv, 2048, 0
            yield key, kv, 32768, 1024
            if len(sizes) > 2:
                yield key, kv, min(65536, 2 ** (limit.bit_length() - 1)), min(4096, sizes[-1])


def filename(case):
    return hashlib.sha256(json.dumps(case).encode("ascii")).hexdigest() + ".json"


def run(binary, device, model, case):
    key, kv, n, cache = case
    args = SimpleNamespace(kv=kv, device=device, context=n, no_kv_offload=False)
    report = {"case": case}
    try:
        rows = m.device.probe(binary, model, args, "all", cache)["rows"]
    except subprocess.TimeoutExpired:
        report["error"] = "Timeout"
    except ValueError:
        report["error"] = "No complete CLI report"
    else:
        if [r["kind"] for r in rows] == ["device", "host"]:
            report["device"] = rows[0]["name"]
            report["mib"] = [r[k] for r in rows for k in ("model", "context", "compute", "self")]
        else:
            report["error"] = "Unexpected device layout"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default=m.device.BINARY)
    parser.add_argument("--device", default="Vulkan0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    binary = shutil.which(args.binary)
    if not binary:
        parser.error(m.device.USAGE)
    wanted = m.read_builds()
    catalog = json.loads((m.ROOT / "docs/catalog.json").read_text())
    cases = defaultdict(list)
    for case in witnesses(wanted, catalog):
        cases[case[0]].append(case)
    items, data = m.templates({key: wanted[key] for key in cases})
    args.output.mkdir(parents=True, exist_ok=True)
    for key, batch in cases.items():
        if shutil.disk_usage(args.output).free < 256 * m.MIB:
            raise OSError("Allow space for the temporary headers and reports")
        with tempfile.TemporaryDirectory(dir=args.output) as tmp:
            model = m.device.prepare(Path(tmp), items[key], data)
            ok = 0
            for case in batch:
                f = args.output / filename(case)
                if f.exists():
                    row = json.loads(f.read_text())
                    if row["case"] != list(case) or row.get("device", args.device) != args.device:
                        raise ValueError(f"Check saved report for {key}")
                else:
                    row = run(binary, args.device, model, case)
                    with f.open("x", encoding="utf-8") as file:
                        json.dump(row, file, sort_keys=True, separators=(",", ":"))
                ok += "mib" in row
            print(key, ok, "complete out of", len(batch), flush=True)


if __name__ == "__main__":
    main()
