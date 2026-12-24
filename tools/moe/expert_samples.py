"""Check the first, middle and last -ncmoe settings on the 614 indexed MoE builds."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path
import shutil
import tempfile

import layers
from layers_cli import capture

m = layers.m
FIELDS = [f"{where}_{field}_mib" for where in ("device", "host")
          for field in ("model", "context", "compute", "total")]
CSV_FIELDS = ["repo_id", "quant", "revision", "main_layers", "n_cpu_moe", "context_tokens", "kv"] + FIELDS


def collect(binary, out):
    wanted = m.read_builds()
    items, data = m.templates(wanted)
    out.mkdir(parents=True, exist_ok=True)
    for key in wanted:
        dest = out / layers.filename(key)
        if dest.exists():
            continue
        if shutil.disk_usage(out).free < 256 * m.MIB:
            raise OSError("Allow space for headers and reports")
        item = items[key]
        n = item["layers"]
        headers = {p["template"]: data[p["template"]] for p in item["parts"]}
        if not m.device.has_experts(headers) or item["limit"] < 32768 or not 1 < n <= 128:
            raise ValueError(f"Check the model geometry for {key}")
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            model = m.device.prepare(Path(tmp), item, headers)
            counts = [0, n // 2, n]
            rows = [[c, *capture(binary, model, "f16", 32768, c)] for c in counts]
        with dest.open("x", encoding="utf-8") as file:
            json.dump({"build": key, "revision": item["revision"], "rows": rows}, file, separators=(",", ":"))
        print(key, counts, "device model MiB", [r[1] for r in rows], flush=True)


def samples(out, index):
    refs = json.loads(gzip.decompress(index.read_bytes()))
    seen = set()
    for src in refs["sources"]:
        for b in src["builds"]:
            key = src["repo"] + ":" + b["quant"]
            group = refs["groups"][b["group"]]
            n = group["layers"]
            report = json.loads((out / layers.filename(key)).read_bytes())
            if report["build"] != key or key in seen or report["revision"] != src["revision"]:
                raise ValueError("Check build and revision")
            seen.add(key)
            rows = report["rows"]
            if [r[0] for r in rows] != [0, n // 2, n]:
                raise ValueError(f"Missing layer setting for {key}")
            # --cpu-moe with a zero expert cache should match the last setting.
            reference, = [r for r in group["kv"]["f16"]["rows"] if r[:2] == [32768, 0]]
            last = [n]
            for i in [2, 5]:
                values = reference[i:i + 3]
                last.extend(v // m.MIB for v in values + [sum(values)])
            if rows[-1] != last:
                raise ValueError(f"Check the --cpu-moe control for {key}")
            for row in rows:
                if len(row) != 9 or not all(type(v) is int and 0 <= v < 2**30 for v in row):
                    raise ValueError("Check layer report units")
                for i in [1, 5]:
                    if not 0 <= row[i + 3] - sum(row[i:i + 3]) <= 2:
                        raise ValueError("Check layer report totals")
                yield [src["repo"], b["quant"], src["revision"], n, row[0], 32768, "f16", *row[1:]]
    if seen != set(m.read_builds()):
        raise ValueError("Missing or unexpected file in the MoE study")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default=m.device.BINARY)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--export", type=Path, help="Check saved reports and write a new CSV. Runs no planner.")
    args = parser.parse_args()
    if args.export:
        rows = list(samples(args.out, m.ROOT / "docs/moe/plans.json.gz"))
        with args.export.open("x", encoding="utf-8", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(CSV_FIELDS)
            writer.writerows(rows)
        print(len(rows), "plans")
    else:
        binary = shutil.which(args.binary)
        if not binary:
            parser.error(m.device.USAGE)
        collect(binary, args.out)


if __name__ == "__main__":
    main()
