"""Check a Cascade 3 file or test a local llama-server without generating text."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import stat
import struct
import sys
import zipfile
from pathlib import Path

from local_server import Rejection, endpoint, require

FLAG = "--override-kv tokenizer.ggml.add_bos_token=bool:false"
QUICK = {
    "hello/auto",
    "system/off",
    "unicode/on",
    "conversation/auto",
    "tool-definition/off",
}


def identify(path, records):
    """Compare the first file's length and header. Never open a second shard."""
    meta = path.stat()
    require(stat.S_ISREG(meta.st_mode), "Choose a regular file.")
    if getattr(meta, "st_file_attributes", 0) & (0x1000 | 0x40000 | 0x400000):
        raise ValueError("Choose a fully downloaded local file.")
    pool = [entry for entry in records if entry["bytes"] == meta.st_size]
    sizes = {entry["header_bytes"] for entry in pool}
    if not pool:
        return []
    require(24 <= min(sizes) <= max(sizes) <= 8 * 2**20, "Unexpected header length.")
    with path.open("rb") as stream:
        require(os.path.samestat(meta, os.fstat(stream.fileno())), "File replaced.")
        data = stream.read(max(sizes))
        after = os.fstat(stream.fileno())
    require(
        len(data) == max(sizes)
        and meta.st_size == after.st_size
        and meta.st_mtime_ns == after.st_mtime_ns,
        "File changed during the check.",
    )
    hashes = {n: hashlib.sha256(data[:n]).hexdigest() for n in sizes}
    hits = []
    for row in pool:
        signature = hashes[row["header_bytes"]]
        if signature in (row["header_sha256"], row["other_header_sha256"]):
            hits.append(
                {
                    "repo": row["repo"],
                    "path": row["path"],
                    "revision": row["revision"],
                    "add_bos": signature == row["header_sha256"],
                }
            )
    return hits


def query(post, case):
    body = case["body"]
    row = {"case": case["case"], "expected": case["tokens"]}
    try:
        prompt = post("/apply-template", body).get("prompt")
        require(isinstance(prompt, str), "No text from /apply-template.")
        tokens = post(
            "/tokenize", {"content": prompt, "add_special": True, "parse_special": True}
        ).get("tokens")
        count = post("/v1/chat/completions/input_tokens", body).get("input_tokens")
    except Rejection:
        return {**row, "status": "rejected"}
    require(
        isinstance(tokens, list)
        and all(type(t) is int and 0 <= t < 2**32 for t in tokens)
        and type(count) is int
        and count >= 0,
        "Unexpected token list or count.",
    )
    digest = hashlib.sha256(struct.pack(f"<{len(tokens)}I", *tokens)).hexdigest()
    if count != len(tokens):
        status = "count_conflict"
    elif digest == case["sha256"]:
        status = "match"
    elif digest == case["with_bos_sha256"]:
        status = "extra_bos"
    else:
        status = "different"
    return {
        **row,
        "status": status,
        "input_tokens": count,
        "rendered_tokens": len(tokens),
    }


def show_files(hits):
    if not hits:
        print("No known header. Check part one, or test a running server with --port.")
        return
    print(
        "Matched by size and first header only. Weight contents and later parts are unchecked."
    )
    for entry in hits:
        print(entry["repo"], entry["revision"][:12], entry["path"])
    if all(r["add_bos"] for r in hits):
        print(
            "The file enables an extra <s>. Add this option once when starting llama-server:"
        )
        print(FLAG)
    else:
        print(
            "The header has automatic BOS disabled. No additional override is needed."
        )


def show_server(rows):
    matches = sum(r["status"] == "match" for r in rows)
    print(
        f"{matches}/{len(rows)} reconstructed token sequences and server counts match NVIDIA."
    )
    for row in rows:
        if row["status"] != "match":
            print(row["case"], row["status"])
    if all(r["status"] == "extra_bos" for r in rows):
        print(
            "Every check found one extra <s>. Restart llama-server with this option and retest:"
        )
        print(FLAG)
    elif matches != len(rows):
        print("Check the selected model, template, tokenizer and server settings.")


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", type=Path, help="first local GGUF, read-only")
    source.add_argument("--port", type=int, help="test a llama-server on 127.0.0.1")
    source.add_argument("--socket", type=Path, help="test a local Unix socket")
    cli.add_argument(
        "--quick", action="store_true", help="send five of the 36 synthetic cases"
    )
    cli.add_argument(
        "--with-key",
        action="store_true",
        help="use NEMO_CHECK_API_KEY for the local server",
    )
    cli.add_argument("--json", action="store_true")
    args = cli.parse_args()
    if args.model is not None and (args.quick or args.with_key):
        cli.error("--quick and --with-key only apply to a running server")
    try:
        with zipfile.ZipFile(sys.argv[0]) as package:
            data = json.loads(package.read("checks.json"))
        if args.model is not None:
            hits = identify(args.model, data["files"])
            if args.json:
                print(json.dumps({"matches": hits}, indent=2))
            else:
                show_files(hits)
            return 0 if hits else 1
        key = os.getenv("NEMO_CHECK_API_KEY", "") if args.with_key else None
        post = endpoint(args.port, args.socket, key)
        requests = [r for r in data["cases"] if not args.quick or r["case"] in QUICK]
        require(len(requests) == (5 if args.quick else 36), "Missing test cases.")
        rows = [query(post, test) for test in requests]
        if args.json:
            print(json.dumps({"results": rows}, indent=2))
        else:
            show_server(rows)
        return int(any(r["status"] != "match" for r in rows))
    except (OSError, ValueError, http.client.HTTPException, zipfile.BadZipFile) as exc:
        print("Could not complete the check.", type(exc).__name__, file=sys.stderr)
        if isinstance(exc, ValueError):
            print(exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
