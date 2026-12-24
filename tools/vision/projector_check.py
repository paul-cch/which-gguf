"""Check one Qwen4 BF16 mmproj locally. --audit also fetches pinned GGUF headers."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
import tempfile
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[2]
PAYLOAD = 902_802_368
BLOCK = 2**20
LENGTH = {"BF16": 2, "F32": 4}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def rows(name):
    with (ROOT / "data" / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def directory():
    files = rows("qwen4-projectors.csv")
    tensors = rows("qwen4-projector-tensors.csv")
    unique = {}
    locations = set()
    for rec in files:
        for key in ("bytes", "header_bytes"):
            rec[key] = int(rec[key])
        where = (rec["repo"], rec["path"])
        require(
            re.fullmatch(r"[a-zA-Z0-9._-]+/[a-zA-Z0-9._-]+", rec["repo"])
            and re.fullmatch(r"[a-f0-9]{40}", rec["revision"])
            and re.fullmatch(r"[a-zA-Z0-9._/-]+", rec["path"])
            and all(part not in ("", ".", "..") for part in rec["path"].split("/"))
            and where not in locations,
            "Check the pinned file paths",
        )
        locations.add(where)
        require(
            rec["order"] in {"A", "B"}
            and 24 <= rec["header_bytes"] <= 65536
            and rec["header_bytes"] + PAYLOAD == rec["bytes"],
            "Check the file layout",
        )
        for field in ("sha256", "header_sha256"):
            require(re.fullmatch("[a-f0-9]{64}", rec[field]), "Check the digest")
        prev = unique.setdefault(rec["sha256"], rec)
        for key in ("bytes", "header_bytes", "header_sha256", "order"):
            require(rec[key] == prev[key], "Conflicting file entries")
    require(
        len(tensors) == len({row["name"] for row in tensors}) == 334
        and len(locations) == 54
        and len(unique) == 34
        and len({row["repo"] for row in files}) == 53,
        "Check the number of files and tensors",
    )
    for t in tensors:
        for key in ("offset_A", "offset_B", "bytes"):
            t[key] = int(t[key])
        dims = [int(x) for x in t["shape"].split("x")]
        require(
            1 <= len(dims) <= 4
            and min(dims) > 0
            and t["type"] in LENGTH
            and math.prod(dims) * LENGTH[t["type"]] == t["bytes"]
            and re.fullmatch("[a-f0-9]{64}", t["sha256"]),
            "Check tensor sizes and hashes",
        )
    for order in ("A", "B"):
        end = 0
        for t in sorted(tensors, key=lambda x: x["offset_" + order]):
            require(t["offset_" + order] == end, "Gap or overlap in tensor data")
            end += t["bytes"]
        require(end == PAYLOAD, "Check the tensor byte count")
    return files, unique, tensors


def blocks(stream, size):
    while size:
        block = stream.read(min(size, BLOCK))
        require(block, "The file ended early")
        size -= len(block)
        yield block


def identify(path, files):
    size = path.stat().st_size
    require(any(r["bytes"] == size for r in files), "File size outside this sample")
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    matches = [r for r in files if r["bytes"] == size and r["sha256"] == digest]
    require(matches, "The full digest does not match this sample")
    return matches


def check_tensors(stream, source, tensors):
    pos = source["header_bytes"]
    key = "offset_" + source["order"]
    stream.seek(0)
    header = stream.read(pos)
    require(hashlib.sha256(header).hexdigest() == source["header_sha256"], "Wrong header")
    for t in sorted(tensors, key=lambda x: x[key]):
        require(stream.tell() == pos + t[key], "Unexpected tensor offset")
        digest = hashlib.sha256()
        for block in blocks(stream, t["bytes"]):
            digest.update(block)
        require(digest.hexdigest() == t["sha256"], "Different tensor " + t["name"])
    require(not stream.read(1), "Extra data at end of file")
    return header


def fetch_header(rec):
    import requests

    url = "https://huggingface.co/{repo}/resolve/{revision}/".format(**rec)
    n = rec["header_bytes"]
    fields = {"Range": f"bytes=0-{n - 1}", "Accept-Encoding": "identity"}
    try:
        with requests.get(
            url + quote(rec["path"]), headers=fields, stream=True, timeout=(12, 35)
        ) as reply:
            require(
                reply.status_code == 206
                and reply.headers.get("Content-Range") == f"bytes 0-{n - 1}/{rec['bytes']}",
                "Expected a bounded range for " + rec["repo"],
            )
            data = reply.raw.read(n + 1)
    except requests.RequestException:
        raise ValueError("Header request failed for " + rec["repo"]) from None
    require(
        len(data) == n and hashlib.sha256(data).hexdigest() == rec["header_sha256"],
        "Unexpected header for " + rec["repo"],
    )
    return data


def inspect_header(header, rec, tensors):
    from gguf import GGUFReader

    # gguf-py memory maps the tensor region. Supply a sparse placeholder.
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "header.gguf"
        with path.open("xb") as f:
            f.write(header)
            f.truncate(rec["bytes"])
        reader = GGUFReader(path)
        require(reader.data_offset == len(header), "Wrong header boundary")
        index = {x.name: x for x in reader.tensors}
        require(len(index) == len(reader.tensors) == len(tensors), "Wrong tensor count")
        for t in tensors:
            x = index[t["name"]]
            require(
                x.tensor_type.name == t["type"]
                and "x".join(str(int(v)) for v in x.shape) == t["shape"]
                and x.n_bytes == t["bytes"]
                and x.data_offset == len(header) + t["offset_" + rec["order"]],
                "Descriptor mismatch for " + t["name"],
            )
        # Include the field name, encoded type and value. Compare all vision
        # settings, even if a future exporter adds an unfamiliar metadata key.
        return {
            key: hashlib.sha256(b"".join(v.tobytes() for v in field.parts)).hexdigest()
            for key, field in reader.fields.items()
            if key != "GGUF.kv_count" and not key.startswith(("general.", "brewery."))
        }


def audit(stream, source, header, unique, tensors, fetch=fetch_header):
    reference = inspect_header(header, source, tensors)
    require("clip.projector_type" in reference, "Missing CLIP settings")
    groups = {"A": {}, "B": {}}
    received = 0
    for digest, rec in unique.items():
        data = header
        if digest != source["sha256"]:
            data = fetch(rec)
            received += len(data)
        require(inspect_header(data, rec, tensors) == reference, "Vision settings differ")
        groups[rec["order"]][digest] = hashlib.sha256(data)
    for order, states in groups.items():
        for t in sorted(tensors, key=lambda x: x["offset_" + order]):
            stream.seek(source["header_bytes"] + t["offset_" + source["order"]])
            for block in blocks(stream, t["bytes"]):
                for h in states.values():
                    h.update(block)
        for expected, state in states.items():
            require(state.hexdigest() == expected, "Failed to reproduce " + expected)
    return received


def export(files):
    data = [
        [r["repo"], r["revision"], r["path"], r["bytes"], r["sha256"], r["order"]]
        for r in files
    ]
    content = json.dumps(data, ensure_ascii=True, separators=(",", ":"))
    return "// Generated from data/qwen4-projectors.csv\nconst QwenVisionFiles = " + content + ";\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, nargs="?")
    parser.add_argument("--audit", action="store_true", help="Also request the other headers")
    parser.add_argument("--export", action="store_true", help="Rebuild the browser index")
    args = parser.parse_args()
    files, unique, tensors = directory()
    if args.export:
        if args.file or args.audit:
            parser.error("Use --export on its own")
        (ROOT / "docs/mmproj/files.js").write_text(export(files), encoding="utf-8")
        return
    if not args.file or not args.file.is_file():
        parser.error("Supply a local Qwen4-35B-A3B BF16 projector")
    matches = identify(args.file, files)
    source = matches[0]
    with args.file.open("rb") as stream:
        header = check_tensors(stream, source, tensors)
        print(f"Matched {len(tensors)} tensors and {PAYLOAD:,} bytes in order {source['order']}.")
        print("Full SHA-256", source["sha256"])
        for match in matches:
            print(match["repo"], match["path"], match["revision"])
        if args.audit:
            n = audit(stream, source, header, unique, tensors)
            print(f"Reproduced {len(unique)} file hashes for {len(files)} paths using {n:,} header bytes.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, ImportError) as error:
        print(f"Check failed. {error}", file=sys.stderr)
        sys.exit(1)
