"""Cross-check llama-fit-params against a one-slot, CPU-only llama-server plan."""

from __future__ import annotations

import argparse
import csv
import io
import itertools
import json
import os
import subprocess
import tempfile
from pathlib import Path

from convert import FINAL, HEADER, digest, require
from plans import CACHES, CONTEXTS, sources, sparse

MIB = 2**20


def key(row):
    return row["quant"], row["engram"], int(row["context_tokens"]), row["cache"]


def run(program, cache, fit, table):
    src = sources()
    with fit.open(newline="") as stream:
        raw = list(csv.DictReader(stream))
    reference = {key(r): r for r in raw}
    types = ["PTQ1_0"] if table else [k for k in src["tables"] if k != "MXFP8"]
    require(
        len(reference) == len(raw)
        and set(reference)
        == set(itertools.product(src["builds"], types, CONTEXTS, CACHES)),
        "Invalid baseline grid",
    )
    if table is not None:
        receipt = json.loads((table.parent / "conversion.json").read_bytes())
        require(
            table.stat().st_size == FINAL and digest(table) == receipt["output_sha256"],
            "Incorrect converted table",
        )
    output = []
    for quant, build in src["builds"].items():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            folder = Path(tmp)
            parts = build["parts"]
            missing = parts[build["slot"] - 1]
            local = [sparse(folder, cache, item) for item in parts if item != missing]
            require(
                not (folder / Path(missing["path"]).name).exists(),
                "Unexpected bundled table",
            )
            for code in types:
                path = table or sparse(folder, cache, src["tables"][code])
                res = subprocess.run(
                    [program, local[0], path],
                    text=True,
                    check=True,
                    capture_output=True,
                    timeout=180,
                )
                seen = set()
                for row in csv.DictReader(io.StringIO(res.stdout)):
                    actual = {
                        k: (int(v) if k != "cache" else v) for k, v in row.items()
                    }
                    k = quant, code, actual["context_tokens"], actual["cache"]
                    require(k in reference and k not in seen, "Unexpected server case")
                    seen.add(k)
                    base = reference[k]
                    full = actual["total_bytes"]
                    require(
                        full
                        == sum(
                            actual[f + "_bytes"]
                            for f in ("model", "context", "compute")
                        ),
                        "Incorrect sum",
                    )
                    require(
                        actual["lazy_bytes"]
                        == (path.stat().st_size - HEADER + 31) // 32 * 32,
                        "Unexpected lazy size",
                    )
                    require(
                        int(base["table_bytes"]) == path.stat().st_size,
                        "Incorrect table",
                    )
                    require(
                        all(
                            int(base[f + "_mib"]) == actual[f + "_bytes"] // MIB
                            for f in ("model", "context")
                        ),
                        "Weight or cache mismatch",
                    )
                    output.append({**base, **actual})
                require(
                    len(seen) == len(CONTEXTS) * len(CACHES),
                    "Incomplete server results",
                )
            print(quant, len(output), "server plans", flush=True)
    require(
        set(map(key, output)) == set(reference) and len(output) == len(reference),
        "Grid mismatch",
    )
    group = {}
    for row in output:
        q, code, n, kv = key(row)
        values = (row["model_bytes"], row["context_bytes"], row["compute_bytes"])
        if q in ("Q8_0", "BF16", "UD-Q8_K_XL"):
            require(
                values == group.setdefault((code, n, kv), values),
                "Same main weights gave different plans",
            )
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("program", "cache", "fit", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--ptq", type=Path)
    args = cli.parse_args()
    require(
        not args.output.exists() and not args.output.is_symlink(), "Choose a new report"
    )
    os.umask(0o077)
    results = run(args.program, args.cache, args.fit, args.ptq)
    with args.output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
