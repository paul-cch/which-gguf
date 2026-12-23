"""Plan the final Last Loop file on a CPU. Match every batch case to llama-fit-params."""

import argparse
import csv
import json
import sys
from pathlib import Path

from common import BYTES, FILE, HEAD, digest, require

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import replay


def measure(args):
    path = args.folder / FILE
    report = json.loads((args.folder / "audit.json").read_bytes())
    require(
        path.stat().st_size == BYTES and digest(path) == report["sha256"],
        "Unaudited GGUF",
    )
    m = replay.sources()
    # parse() uses these metadata fields to associate records with their source.
    # This file has no Hub revision until its checks pass. Export its hash instead.
    item = {
        "bytes": BYTES,
        "header_bytes": HEAD,
        "default_loops": 4,
        "name": "LastLoop-Q4_K_M",
        "path": FILE,
        "sha256": report["sha256"],
        "repo": "",
        "revision": "",
    }
    plans = []
    for batch in (False, True):
        raw = replay.measure(args.program.resolve(), path, batch)
        rows = list(replay.parse(raw, item, m["architecture"]))
        plans.append(rows)
    checks = 0
    merged = []
    for a, b in zip(*plans, strict=True):
        row = {k: v for k, v in a.items() if k not in ("repo_id", "revision")}
        require(
            all(a[k] == b[k] for k in a if k not in ("compute_bytes", "total_bytes"))
            and a["compute_bytes"] <= b["compute_bytes"],
            "Variant disagreement",
        )
        row["default_mode"] = "last_loop"
        row.update(
            fit_compute_bytes=b["compute_bytes"], fit_total_bytes=b["total_bytes"]
        )
        replay.fit_check(args.fit.resolve(), path, b)
        checks += 1
        if (
            b["loops"] == 4
            and b["mode"] == "last_loop"
            and b["context_tokens"] == 8192
            and b["cache"] == "f16"
        ):
            replay.fit_check(args.fit.resolve(), path, b, defaults=True)
            checks += 1
        merged.append(row)
        if len(merged) % 24 == 0:
            print(len(merged), "of", len(replay.CASES), "context plans", flush=True)
    require(checks == 193 and len(merged) == 192, "Incomplete CLI checks")
    with args.output.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=merged[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(merged)
    print(checks, "fit checks", digest(args.output))
    for row in merged:
        if row["loops"] == 4 and row["context_tokens"] == 262144:
            print(
                row["mode"],
                row["cache"],
                row["total_bytes"],
                round(row["total_bytes"] / 2**30, 3),
                "GiB",
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "program", "fit", "output"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    require(not args.output.exists(), "Use a new output file")
    measure(args)
