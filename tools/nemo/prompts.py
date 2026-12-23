"""Replay a fixed Mistral 5 Nano chat test without loading any weights."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from cases import cases

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from collect import WORK, prepare

REFERENCE = "a827147b1275cdeb6b417a1fa665baa334288295c3297aaa57d90da08efa3278"


def require(ok, text):
    if not ok:
        raise ValueError(text)


def token_hash(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def reference(path):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == REFERENCE, "Unexpected reference file")
    records = json.loads(data)["cases"]
    for row, fixture in zip(records, cases(), strict=True):
        require(
            row["body"] == fixture["body"]
            and all(row[k] == fixture[k] for k in ("category", "history", "effort")),
            "Different fixture",
        )
    return records


def render(binary, first, records, override=None):
    cmd = ["prlimit", "--as=2147483648", "--cpu=500", "--core=0", "--", binary, first]
    if override is not None:
        cmd.append(override)
    data = b"".join(
        (json.dumps(c["body"], ensure_ascii=False) + "\n").encode() for c in records
    )
    proc = subprocess.run(
        cmd, input=data, capture_output=True, timeout=1400, check=True
    )
    metadata = re.findall(
        rb"^template_bytes=(\d+) enable_thinking=(\d)$", proc.stderr, re.MULTILINE
    )
    require(len(metadata) == 1, "Missing renderer metadata")
    results = [json.loads(line) for line in proc.stdout.splitlines()]
    require(len(results) == len(records), "Lost requests")
    return results, int(metadata[0][0])


def embedded_hash(first, size):
    if not size:
        return None
    key = b"tokenizer.chat_template"
    start = struct.pack("<Q", len(key)) + key + struct.pack("<IQ", 8, size)
    with first.open("rb") as f:
        header = f.read(32 * 2**20)
    require(header.count(start) == 1, "Expected a single embedded template")
    i = header.index(start) + len(start)
    data = header[i : i + size]
    require(len(data) == size, "Truncated template")
    return hashlib.sha256(data).hexdigest()


def score(ref, got):
    expected = ref["tokens"]
    row = {k: ref[k] for k in ("category", "history", "effort")}
    row.update(expected_tokens=len(expected), expected_sha256=token_hash(expected))
    if "error" in got:
        return {
            **row,
            "status": "rejected",
            "tokens": None,
            "sha256": None,
            "first_difference": None,
        }
    actual = got["tokens"]
    require(
        actual and all(type(i) is int and 0 <= i < 262144 for i in actual),
        "Invalid token IDs",
    )
    same = expected == actual
    diff = (
        None
        if same
        else next(
            (
                i
                for i, (a, b) in enumerate(zip(expected, actual, strict=False))
                if a != b
            ),
            min(len(expected), len(actual)),
        )
    )
    return {
        **row,
        "status": "match" if same else "different",
        "tokens": len(actual),
        "sha256": token_hash(actual),
        "first_difference": diff,
    }


def write_csv(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    records = reference(args.reference)
    expected = hashlib.sha256(args.renderer.read_bytes()).hexdigest()
    override = (
        hashlib.sha256(args.override.read_bytes()).hexdigest()
        if args.override
        else None
    )
    out = args.out
    if not args.resume:
        out.mkdir()
    require(
        out.is_dir() and not out.is_symlink() and not (out / "prompts.csv").exists(),
        "Use a clean output folder",
    )
    sources = json.loads((HERE / "sources.json").read_bytes())
    all_rows = []
    (WORK / "headers").mkdir(parents=True, exist_ok=True)
    for source in sources:
        for v in source["variants"]:
            sha = v["files"][0]["sha256"]
            checkpoint = out / (sha + ".json")
            mark = {
                "renderer": expected,
                "override": override,
                "reference": REFERENCE,
                "first": sha,
            }
            if checkpoint.exists():
                result = json.loads(checkpoint.read_bytes())
                require(args.resume and result["program"] == mark, "Changed checkpoint")
            else:
                with tempfile.TemporaryDirectory(dir=out) as folder:
                    first = prepare(source, v, Path(folder))
                    got, size = render(args.renderer, first, records, args.override)
                    templ = embedded_hash(first, size)
                result = {"program": mark, "template": templ, "responses": got}
                with checkpoint.open("x") as f:
                    json.dump(result, f, ensure_ascii=False)
            meta = {
                "repo_id": source["repo"],
                "revision": source["revision"],
                "quant": v["quant"],
                "embedded_template_sha256": result["template"],
                "override_sha256": override,
            }
            rows = [
                {**meta, **score(ref, a)}
                for ref, a in zip(records, result["responses"], strict=True)
            ]
            all_rows.extend(rows)
            print(
                source["repo"].split("/")[0],
                v["quant"],
                sum(r["status"] == "match" for r in rows),
                "matched",
                sum(r["status"] == "rejected" for r in rows),
                "rejected",
                flush=True,
            )
    require(len(all_rows) == 31 * 160, "Incomplete grid")
    write_csv(out / "prompts.csv", all_rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--renderer", type=Path, required=True)
    cli.add_argument("--reference", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--override", type=Path)
    cli.add_argument("--resume", action="store_true")
    os.umask(0o077)
    run(cli.parse_args())
