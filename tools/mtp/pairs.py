"""Plan same-revision draft pairs, with one original-header control per draft file."""

from __future__ import annotations

import csv
import hashlib
import io
import itertools
import json
import os
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

from sidecars import SHAPES, TABLE, fetch_header
from snapshot import BIN, WORK, device, identity, require, snapshot, write

FIELDS = (
    "draft_index",
    "kv_type",
    "context_tokens",
    "draft_max",
    "rollback_rows",
    "model_bytes",
    "target_context_bytes",
    "target_compute_bytes",
    "draft_model_bytes",
    "draft_context_bytes",
    "draft_compute_bytes",
    "shared_kv",
    "shared_compute_bytes",
    "total_bytes",
)
INPUTS = ("paired.cpp", "contexts.h", "pairs.py")
MISSING = "tensor 'token_embd.weight' not found"


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def sources(builds):
    plain = {
        (x["repo_id"], x["revision"], x["quant"])
        for x in read(BIN / "inventory.csv")
        if x["status"] == "none"
    }
    drafts = defaultdict(list)
    for row in read(TABLE):
        drafts[row["repo_id"], row["revision"]].append(row)
    result = []
    for b in builds:
        files = drafts.get(identity(b)[:2])
        if files and identity(b) in plain:
            require(b["limit"] >= 131072, "Short target")
            result.append((b, files))
    require(
        len(result) == 199 and sum(len(d) for _, d in result) == 596,
        "Changed candidate set",
    )
    return result


def decode(raw, build, drafts, probe=False):
    reader = csv.DictReader(io.StringIO(raw))
    require(reader.fieldnames == list(FIELDS), "Unexpected planner format")
    plain, rows = {}, []
    contexts = (
        (2048,)
        if probe
        else tuple(n for n in (2**p for p in range(11, 19)) if n <= build["limit"])
    )
    limits = (0, 2) if probe else (0, 1, 2, 4, 8)
    pending = set(
        itertools.product(range(len(drafts)), ("f16", "q8_0", "q4_0"), contexts, limits)
    )
    for line in reader:
        r = {k: v if k == "kv_type" else int(v) for k, v in line.items()}
        index, kv, n, limit = (r[k] for k in FIELDS[:4])
        require((index, kv, n, limit) in pending, "Unknown or duplicate condition")
        pending.remove((index, kv, n, limit))
        require(all(v >= 0 for k, v in r.items() if k != "kv_type"), "Negative count")
        require(r["rollback_rows"] in (0, limit), "Unexpected rollback limit")
        a, b = r["target_compute_bytes"], r["draft_compute_bytes"]
        weights = r["model_bytes"]
        additional = r["draft_model_bytes"]
        require(a and weights and r["target_context_bytes"], "Missing primary buffers")
        require(
            bool(b) == bool(additional) == bool(limit), "Draft not switched correctly"
        )
        require(
            r["shared_kv"] == int(bool(limit) and build["architecture"] == "gemma4"),
            "Cache sharing",
        )
        require(
            bool(r["draft_context_bytes"]) == bool(limit) or r["shared_kv"],
            "Missing draft context",
        )
        require(r["shared_compute_bytes"] == min(a, b), "Unexpected compute sharing")
        total = (
            weights
            + additional
            + r["target_context_bytes"]
            + r["draft_context_bytes"]
            + max(a, b)
        )
        require(total == r["total_bytes"], "Incorrect total")
        if not limit:
            plain.setdefault((kv, n), r)
            require(total == plain[kv, n]["total_bytes"], "Inconsistent baseline")
        base = plain[kv, n]
        require(
            base["model_bytes"] == weights,
            "Loading a separate draft changed the target",
        )
        r["overhead_bytes"] = total - base["total_bytes"]
        rows.append(r)
    require(not pending, "Missing plans")
    return rows


def prefix(part, original):
    sha = part["sha256"]
    if original:
        header = (WORK / "headers" / sha).read_bytes()
        require(
            len(header) == int(part["bytes"]) - int(part["payload_bytes"]),
            "Changed original header",
        )
    else:
        header = (SHAPES / (sha + ".template")).read_bytes()
        require(
            hashlib.sha256(header).hexdigest() == part["template"],
            "Changed draft template",
        )
    return header


def run(build, data, drafts, probe=False, original=False):
    with tempfile.TemporaryDirectory(dir=BIN) as tmp:
        folder = Path(tmp)
        if original:
            for part in build["parts"]:
                fetch_header(build, part)
            data = {p["template"]: prefix(p, True) for p in build["parts"]}
        first = device.prepare(folder, build, data)
        args = [BIN / "paired"] + (["--probe"] if probe else []) + [first]
        for i, d in enumerate(drafts):
            path = folder / f"draft-{i}.gguf"
            device.sparse(path, prefix(d, original), int(d["payload_bytes"]))
            args.append(path)
        v = subprocess.run(
            ["prlimit", "--as=3221225472", "--cpu=220", "--core=0", "--", *args],
            check=False,
            env={
                **os.environ,
                "OMP_NUM_THREADS": "1",
                "LLAMA_SHARE_COMPUTE_BUFFERS": "1",
            },
            timeout=1500,
            capture_output=True,
            text=True,
        )
        if v.returncode:
            if probe and len(drafts) == 1 and v.returncode == 1 and MISSING in v.stderr:
                return None
            raise RuntimeError(
                f"Planner exit {v.returncode} after {len(v.stdout.splitlines())} lines. {v.stderr[-300:]}"
            )
    return v.stdout


def checkpoint(folder, build, data, drafts, probe=False):
    parts = [(p["template"], int(p["payload_bytes"])) for p in build["parts"] + drafts]
    inputs = [p["sha256"] for p in build["parts"] + drafts] if probe else []
    name = hashlib.sha256(json.dumps([parts, probe, inputs]).encode()).hexdigest()
    dest = folder / (name + ".csv")
    if dest.exists():
        raw = dest.read_text()
    else:
        raw = run(build, data, drafts, probe)
        if probe:
            require(
                raw == run(build, data, drafts, True, True),
                "Original metadata gave different plans",
            )
        if raw is not None:
            decode(raw, build, drafts, probe)
        scratch = dest.with_suffix(".partial")
        scratch.write_text(raw if raw is not None else MISSING)
        scratch.replace(dest)
    if raw in (None, MISSING):
        require(
            probe and len(drafts) == 1 and "-shared-" in drafts[0]["path"],
            "Unexpected rejection",
        )
        return None
    return decode(raw, build, drafts, probe)


def main():
    builds, data = snapshot()
    pairs = sources(builds)
    h = hashlib.sha256((BIN / "paired").read_bytes())
    for name in INPUTS:
        h.update(Path(__file__).with_name(name).read_bytes())
    folder = BIN / ("pairs-" + h.hexdigest()[:16])
    folder.mkdir(mode=0o700, exist_ok=True)
    tested = {}
    checks = []
    for b, drafts in pairs:
        for d in drafts:
            key = d["sha256"]
            if key in tested:
                continue
            print("Control", len(tested) + 1, d["repo_id"], d["path"], flush=True)
            rows = checkpoint(folder, b, data, [d], True)
            checks.append(
                {
                    **d,
                    "control_quant": b["quant"],
                    "matching_plans": len(rows or []),
                    "status": "planned" if rows else "missing_token_embedding",
                }
            )
            tested[key] = rows
    write(checks, BIN / "controls.csv")
    print(
        "Header controls",
        len(checks),
        "accepted",
        sum(bool(v) for v in tested.values()),
        flush=True,
    )
    results = []
    for i, (b, files) in enumerate(pairs, 1):
        candidates = [d for d in files if tested[d["sha256"]]]
        require(candidates, "No usable draft")
        print(i, "of", len(pairs), b["repo"], b["quant"], len(candidates), flush=True)
        rows = checkpoint(folder, b, data, candidates)
        for row in rows:
            d = candidates[row.pop("draft_index")]
            if (
                b["quant"]
                == next(
                    c["control_quant"] for c in checks if c["sha256"] == d["sha256"]
                )
                and row["context_tokens"] == 2048
                and row["draft_max"] in (0, 2)
            ):
                require(
                    {"draft_index": 0, **row} in tested[d["sha256"]],
                    "Paired result differs from control",
                )
            results.append(
                {
                    "repo_id": b["repo"],
                    "revision": b["revision"],
                    "quant": b["quant"],
                    "architecture": b["architecture"],
                    "draft_file": d["path"],
                    **row,
                }
            )
    write(results, BIN / "separate.csv")
    print("Validated", len(results), "separate CPU plans", flush=True)


if __name__ == "__main__":
    main()
