"""Reproduce the CPU plans for one build or the entire snapshot without downloads."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import re
import tarfile
import tempfile
from collections import defaultdict
from pathlib import Path

import measure
import pairs
from snapshot import BIN, ROOT, identity, require, scan, snapshot

DATA = ROOT / "data"
ARCHIVE = DATA / "mtp-templates.tar.xz"
SHA256 = "a711d2fa89afc730c19b99ad896b6fc45a846bd547f9d6795c4064e42eb89f1b"
SETTINGS = ("kv_type", "context_tokens", "draft_max")


def pack():
    shapes = {}
    for row in pairs.read(BIN / "controls.csv"):
        key = row["template"]
        path = pairs.SHAPES / (row["sha256"] + ".template")
        blob = path.read_bytes()
        require(
            hashlib.sha256(blob).hexdigest() == key
            and len(blob) == int(row["header_bytes"]),
            "Changed draft template",
        )
        shapes[key] = blob
    require(len(shapes) == 62, "Unexpected number of templates")
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w:xz", format=tarfile.USTAR_FORMAT) as pack:
        for key, blob in sorted(shapes.items()):
            info = tarfile.TarInfo(key)
            info.size = len(blob)
            pack.addfile(info, io.BytesIO(blob))
    payload = output.getvalue()
    ARCHIVE.write_bytes(payload)
    print(
        len(shapes),
        "templates",
        len(payload),
        "bytes",
        hashlib.sha256(payload).hexdigest(),
    )


def templates():
    data = ARCHIVE.read_bytes()
    require(hashlib.sha256(data).hexdigest() == SHA256, "Different draft archive")
    output = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:xz") as pack:
        for member in pack:
            require(
                member.isfile()
                and re.fullmatch("[a-f0-9]{64}", member.name)
                and 0 < member.size <= 4 * 2**20
                and member.name not in output,
                "Unexpected member",
            )
            blob = pack.extractfile(member).read()
            require(
                hashlib.sha256(blob).hexdigest() == member.name, "Template mismatch"
            )
            output[member.name] = blob
    require(len(output) == 62, "Incomplete archive")
    return output


def lookup(row):
    return row["repo_id"], row["revision"], row["quant"]


def setting(row):
    return tuple(str(row[k]) for k in SETTINGS)


def verify(rows, reference):
    seen = set()
    for row in rows:
        key = setting(row)
        require(key not in seen and key in reference, "Unexpected setting")
        seen.add(key)
        expected = reference[key]
        for field, value in row.items():
            if field == "draft_index":
                continue
            if field == "shared_kv":
                value = bool(value)
            require(str(value) == expected[field], f"{field} differs at {key}")
    require(len(seen) == len(reference), "Missing settings")
    return len(seen)


def select(builds, args):
    if args.all:
        return builds
    matches = [b for b in builds if b["repo"] == args.repo and b["quant"] == args.quant]
    require(
        len(matches) == 1,
        "Give a repository name and exact quantization from mtp-builds.csv",
    )
    return matches


def replay(args):
    builds, data = snapshot()
    selected = select(builds, args)
    wanted = {identity(b) for b in selected}
    inventory = {
        lookup(d): d for d in pairs.read(DATA / "mtp-builds.csv") if lookup(d) in wanted
    }
    drafts = defaultdict(list)
    archive = templates()
    pairs.SHAPES.mkdir(exist_ok=True, mode=0o700)
    for row in pairs.read(DATA / "mtp-drafts.csv"):
        if row["status"] != "planned" or (not args.all and row["repo_id"] != args.repo):
            continue
        require(re.fullmatch("[a-f0-9]{64}", row["sha256"]), "Bad draft digest")
        blob = archive[row["template"]]
        path = pairs.SHAPES / (row["sha256"] + ".template")
        if not path.exists():
            with path.open("xb") as file:
                file.write(blob)
        require(path.read_bytes() == blob, "Changed template in scratch folder")
        drafts[row["repo_id"], row["revision"]].append(row)
    expected = defaultdict(dict)
    with gzip.open(DATA / "mtp-plans.csv.gz", "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            tag = lookup(row)
            if tag not in wanted:
                continue
            bucket = expected[tag, row["draft_file"]]
            key = setting(row)
            require(key not in bucket, "Duplicate row")
            bucket[key] = row
    count = 0
    with tempfile.TemporaryDirectory(dir=BIN) as scratch:
        for b, entry in zip(selected, scan(selected, data), strict=True):
            tag = identity(b)
            detail = inventory[tag]
            require(
                entry["status"] == detail["status"]
                and entry["block_bytes"] == int(detail["block_bytes"]),
                "Changed directory",
            )
            before = count
            if entry["status"] == "embedded":
                rows = measure.measure(b, data, entry, Path(scratch))
                count += verify(rows, expected.pop((tag, "")))
            elif detail["route"] == "separate":
                options = drafts[tag[:2]]
                rows = pairs.checkpoint(Path(scratch), b, data, options)
                for i, option in enumerate(options):
                    subset = [r for r in rows if r["draft_index"] == i]
                    count += verify(subset, expected.pop((tag, option["path"])))
            else:
                require(detail["route"] == "unconfirmed", "Unknown classification")
            if count != before or not args.all:
                print(
                    tag[0],
                    tag[2],
                    detail["route"],
                    count - before,
                    "matched plans",
                    flush=True,
                )
    require(not expected, "Unmatched plans")
    print("Verified", len(selected), "builds and", count, "CPU plans")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", nargs="?")
    parser.add_argument("quant", nargs="?")
    parser.add_argument(
        "--all",
        action="store_true",
        help="verify all indexed builds, including those without a plan",
    )
    parser.add_argument(
        "--pack",
        action="store_true",
        help="package templates from the original header controls",
    )
    args = parser.parse_args()
    if args.pack:
        if args.all or args.repo or args.quant:
            parser.error("Use --pack by itself")
        pack()
    elif (args.all and not args.repo) or (not args.all and args.quant):
        replay(args)
    else:
        parser.error("Give REPO QUANT, --all or --pack")


if __name__ == "__main__":
    main()
