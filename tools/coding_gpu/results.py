"""Reconcile native layer plans with stock llama-fit-params and export the public tables."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fit
import measure

VERSION = "cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4"
SLOTS = measure.SLOTS
MIB = 2**20
BUFFERS = [
    side + "_" + field + "_bytes"
    for side in ("gpu", "host")
    for field in ("weights", "context", "compute")
]
FIELDS = [
    "repo_id",
    "quant",
    "revision",
    "architecture",
    "layers",
    "prediction_layers",
    "experts",
    "external_table",
    "lazy_bytes",
    "context",
    "kv",
    "gpu_layers",
    "cpu_moe",
    "no_kv_offload",
    *BUFFERS,
    "gpu_bytes",
    "host_bytes",
]
CHECKS = [
    "repo_id",
    "quant",
    "revision",
    "gpu_layers",
    "cpu_moe",
    "kv",
    "context",
    "no_kv_offload",
    *(
        side + "_" + field + "_mib"
        for side in ("gpu", "host")
        for field in ("weights", "context", "compute", "total")
    ),
]


def load_inputs(folder, catalog):
    builds, _ = fit.catalog()
    specs = {
        source["repo"] + ":" + item["quant"]: (source, item)
        for source in catalog["sources"]
        for item in source["variants"]
    }
    if specs.keys() != builds.keys() or catalog["snapshot"] != "2026-12-26":
        raise ValueError("Check build coverage")
    for i, (key, build) in enumerate(builds.items()):
        source, item = specs[key]
        if source["revision"] != build["revision"] or item["layers"] != build["layers"]:
            raise ValueError(f"{key} revision or layers changed")
        if [p["sha256"] for p in build["parts"]] != [
            p["sha256"] for p in item["files"]
        ]:
            raise ValueError(f"{key} file identities changed")
        record = json.loads((folder / f"{i:02}.json").read_bytes())
        meta = record["meta"]
        if (
            record["key"] != key
            or meta["lazy"] != item["lazy_bytes"]
            or meta["limit"] != item["context_limit"]
        ):
            raise ValueError(f"{key} is from a different run")
        if (
            record["rows"].keys() != set(fit.placements(build))
            or meta["layers"] != item["layers"]
        ):
            raise ValueError(f"Incomplete layer sweep for {key}")
        layout = fit.LAYOUTS[build["architecture"], build["layers"]]
        if (meta["extra"], meta["experts"]) != layout:
            raise ValueError(f"Unexpected expert or prediction layers for {key}")
        yield build, record


def columns(values, place, ram):
    if len(values) != 6 or not all(type(n) is int and 0 <= n < 2**44 for n in values):
        raise ValueError("Invalid byte counts")
    if min(values[i] for i in (2, 3)) == 0 or (values[0] == 0) != (place == "0"):
        raise ValueError("Missing weights or compute memory")
    if ram and (values[1] or not values[4]):
        raise ValueError("Expected the context in RAM")
    return [*values, sum(values[:3]), sum(values[3:])]


def stock(values):
    return [n // MIB for side in (values[:3], values[3:]) for n in [*side, sum(side)]]


def flags(place):
    return ("all" if place == "experts" else place, place == "experts")


def profile(values, identifiers):
    if len(values) != len(SLOTS) or len({(v[0], v[3]) for v in values}) != 1:
        raise ValueError("Weights or cache coverage changed within a placement")
    blocks = tuple(n for row in values for n in (row[1], row[2], row[4], row[5]))
    return [
        values[0][0],
        values[0][3],
        identifiers.setdefault(blocks, len(identifiers)),
    ]


def table(inputs):
    outputs = []
    checks = []
    identifiers = {}
    brief = {}
    for build, record in inputs:
        meta, rows = record["meta"], record["rows"]
        places = fit.placements(build)
        key = record["key"]
        names = [build["repo"], build["quant"], build["revision"]]
        fixed = [
            *names,
            build["architecture"],
            meta["layers"],
            meta["extra"],
            meta["experts"],
            build.get("ple"),
            meta["lazy"],
        ]
        needs = measure.cases(len(brief), meta)
        if [tuple(row[:4]) for row in record["checks"]] != needs:
            raise ValueError(f"Missing stock checks for {key}")
        for ram, place, kv, ctx, *values in record["checks"]:
            if stock(rows[place][SLOTS.index((ram, kv, ctx))]) != values:
                raise ValueError(f"Stock planner mismatch for {key} {place}")
            checks.append([*names, *flags(place), kv, ctx, ram, *values])
        placements = []
        for place in places:
            values = rows[place]
            placements.append(profile(values, identifiers))
            for (ram, kv, ctx), data in zip(SLOTS, values, strict=True):
                outputs.append(
                    [*fixed, ctx, kv, *flags(place), ram, *columns(data, place, ram)]
                )
        if key in brief:
            raise ValueError(f"Repeated key {key}")
        brief[key] = [build["revision"], meta["extra"], meta["experts"], placements]
    compact = {
        "schema": 2,
        "snapshot": fit.SNAPSHOT,
        "llama": VERSION,
        "templates": fit.SHA256,
        "contexts": measure.CONTEXTS,
        "layer_contexts": measure.GPU_CONTEXTS,
        "caches": fit.CACHES,
        "count": len(outputs),
        "builds": brief,
        "profiles": list(identifiers),
    }
    return compact, outputs, checks


def csv_bytes(headers, rows):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(headers)
    writer.writerows(rows)
    return stream.getvalue().encode()


def export(folder, output):
    catalog = json.loads(
        (HERE.parents[1] / "docs/coding-models/plans.json").read_bytes()
    )
    compact, rows, checks = table(load_inputs(folder, catalog))
    if (len(rows), len(checks), len(compact["builds"])) != (145530, 666, 74):
        raise ValueError("Incomplete coverage")
    output.mkdir()
    raw = json.dumps(compact, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    with (
        (output / "placements.json.gz").open("xb") as file,
        gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0) as zipped,
    ):
        zipped.write(raw)
    (output / "coding-offload-checks.csv").write_bytes(csv_bytes(CHECKS, checks))
    with (
        (output / "coding-offload.csv.gz").open("xb") as f,
        gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as zipped,
    ):
        zipped.write(csv_bytes(FIELDS, rows))
    data = pa.table(dict(zip(FIELDS, zip(*rows, strict=True), strict=True)))
    dest = output / "coding_offload.parquet"
    pq.write_table(data, dest, compression="zstd", use_dictionary=True)
    if not pq.read_table(dest).equals(data):
        raise ValueError("Parquet readback mismatch")
    print(
        f"{len(rows):,} plans, {len(checks)} checks, {len(raw):,} bytes in the browser index"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", type=Path)
    cli.add_argument("destination", type=Path)
    args = cli.parse_args()
    export(args.inputs, args.destination)
