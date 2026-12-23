"""Check Mistral 5 Nano GGUF headers or send synthetic requests to local llama-server."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import socket
import sys
import zipfile
from itertools import zip_longest
from pathlib import Path

TEMPLATE = "mistralai-NemoChonk.jinja"
FILES = (TEMPLATE, "LICENSE.llama.cpp", "LICENSE.mistral.md", "SOURCES.txt")
LIMIT = 1 << 20
QUICK = {
    ("short", "default"),
    ("system-and-history", "low"),
    ("one-tool", "high"),
    ("object", "max"),
    ("parallel", "default"),
}


def require(ok, text):
    if not ok:
        raise ValueError(text)


def identify(path, builds, full=False):
    """Match the first shard only. Optional whole-file SHA-256 disambiguates headers."""
    require(path.is_file(), "Choose a regular file, using part 1 for a split GGUF.")
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        pool = [b for b in builds if b["parts"][0]["bytes"] == size]
        if not pool:
            return []
        lengths = {b["header_bytes"] for b in pool}
        require(0 < min(lengths) <= max(lengths) <= 32 * 2**20, "Invalid header limit")
        prefix = stream.read(max(lengths))
        matched = {
            n: hashlib.sha256(prefix[:n]).hexdigest()
            for n in lengths
            if len(prefix) >= n
        }
        pool = [b for b in pool if matched.get(b["header_bytes"]) == b["header_sha256"]]
        if full and pool:
            digest = hashlib.sha256(prefix)
            while chunk := stream.read(4 * 2**20):
                digest.update(chunk)
            pool = [b for b in pool if b["parts"][0]["sha256"] == digest.hexdigest()]
        return pool


class UnixConnection(http.client.HTTPConnection):
    def __init__(self, path):
        super().__init__("localhost", timeout=15)
        self.path = path

    def connect(self):
        client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            client.settimeout(self.timeout)
            client.connect(str(self.path))
            self.sock = client
        except BaseException:
            client.close()
            raise


class Rejection(Exception):
    """The local server rejected an individual test request."""


def endpoint(port, path, key):
    """Use a fixed numeric loopback address or a user-selected Unix domain socket."""
    require((path is None) != (port is None), "Choose one local server.")
    if path is not None:
        require(
            hasattr(socket, "AF_UNIX") and path.is_socket(), "Expected a Unix socket."
        )
    else:
        require(1 <= port <= 65535, "Invalid TCP port.")
    headers = {"Content-Type": "application/json"}
    if key is not None:
        require(
            key and all("!" <= c <= "~" for c in key),
            "Invalid or missing NEMO_CHECK_API_KEY.",
        )
        headers["Authorization"] = "Bearer " + key

    def post(route, body):
        client = (
            UnixConnection(path)
            if path is not None
            else http.client.HTTPConnection("127.0.0.1", port, timeout=15)
        )
        try:
            client.request(
                "POST", route, json.dumps(body, ensure_ascii=False).encode(), headers
            )
            reply = client.getresponse()
            if reply.status in (400, 422):
                raise Rejection
            if reply.status != 200:
                raise ValueError(
                    f"{route} returned HTTP {reply.status}. Check the server, version and API key."
                )
            raw = reply.read(LIMIT + 1)
            require(len(raw) <= LIMIT, "Oversized server response.")
            try:
                data = json.loads(raw)
            except (UnicodeError, ValueError, RecursionError):
                raise ValueError("The server did not return valid JSON.") from None
            require(isinstance(data, dict), "Expected a JSON object.")
            return data
        finally:
            client.close()

    return post


def compare(post, case):
    body = case["body"]
    expected = case["tokens"]
    result = {k: case[k] for k in ("category", "history", "effort")}
    result["expected_tokens"] = len(expected)
    try:
        prompt = post("/apply-template", body).get("prompt")
        require(isinstance(prompt, str), "No rendered prompt in /apply-template.")
        actual = post(
            "/tokenize", {"content": prompt, "add_special": True, "parse_special": True}
        ).get("tokens")
        count = post("/v1/chat/completions/input_tokens", body).get("input_tokens")
    except Rejection:
        return {**result, "status": "rejected"}
    require(
        isinstance(actual, list)
        and all(type(i) is int and i >= 0 for i in actual)
        and type(count) is int
        and count >= 0,
        "Expected integer token IDs and count.",
    )
    pos = next(
        (i for i, (a, b) in enumerate(zip_longest(expected, actual)) if a != b),
        None,
    )
    if count != len(actual):
        status = "count_conflict"
    elif pos is not None:
        status = "different"
    else:
        status = "match"
    result.update(
        status=status,
        rendered_tokens=len(actual),
        input_tokens=count,
        first_difference=pos,
    )
    if case["history"] == "one-tool":
        result["weather_definition_present"] = (
            "Get the temperature at a location." in prompt
        )
    return result


def evaluate(post, records, quick):
    if quick:
        records = [r for r in records if (r["history"], r["effort"]) in QUICK]
    require(len(records) == (5 if quick else 160), "Unexpected fixture count.")
    rows = [compare(post, r) for r in records]
    return {
        "requests": len(rows),
        "matches": sum(r["status"] == "match" for r in rows),
        "rows": rows,
    }


def extract(archive, directory):
    directory.mkdir(mode=0o700)
    for name in FILES:
        with (directory / name).open("xb") as stream:
            stream.write(archive.read(name))


def describe(build):
    return {
        "repo": build["repo"],
        "revision": build["revision"],
        "quant": build["quant"],
        "embedded_template": bool(build["template"]),
        "matches_by_default": build["defaults"],
        "matches_with_override": build["override"],
    }


def display(result):
    if "template_saved" in result:
        print("Saved the pinned template, both licenses and source links.")
        print("Add --jinja --chat-template-file followed by the path to", TEMPLATE)
    if "candidates" in result:
        print("Compared the first file by", result["method"] + ".")
        if not result["candidates"]:
            print(
                "No match in the 31 builds. Check the first shard or test a running server."
            )
        for row in result["candidates"]:
            print(row["repo"], row["quant"], row["revision"][:12])
            print(
                f"  b13638 replay: {row['matches_by_default']}/160 default, {row['matches_with_override']}/160 with the stock template."
            )
            if not row["embedded_template"]:
                print(
                    "  No embedded chat template. Use --save-template and restart with the Jinja file."
                )
        if len(result["candidates"]) > 1:
            print(
                "These builds share a header. Use --full-hash to compare all bytes of the first file."
            )
    if "server" in result:
        run = result["server"]
        print(
            f"Server check: {run['matches']}/{run['requests']} matched Mistral's rendered IDs and input length."
        )
        issue = next((r for r in run["rows"] if r["status"] != "match"), None)
        if issue:
            print("First issue:", json.dumps(issue, sort_keys=True))
        example = next(
            (r for r in run["rows"] if "weather_definition_present" in r), None
        )
        if example:
            present = "present" if example["weather_definition_present"] else "MISSING"
            print(
                f"Weather tool description {present} ({example['rendered_tokens']} tokens, expected {example['expected_tokens']})."
            )
        print("Only synthetic text inputs. No generated answers or tools were run.")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, help="Local GGUF file or first shard")
    cli.add_argument(
        "--full-hash",
        action="store_true",
        help="Also read every byte of the first file",
    )
    local = cli.add_mutually_exclusive_group()
    local.add_argument("--port", type=int, help="llama-server on 127.0.0.1 only")
    local.add_argument("--socket", type=Path, help="Unix socket for llama-server")
    cli.add_argument(
        "--with-key",
        action="store_true",
        help="Use NEMO_CHECK_API_KEY only for the selected local server",
    )
    cli.add_argument(
        "--quick",
        action="store_true",
        help="Use five synthetic histories instead of all 160 requests",
    )
    cli.add_argument(
        "--save-template",
        type=Path,
        metavar="NEW_DIR",
        help="Write the pinned template and notices into a new directory",
    )
    cli.add_argument(
        "--json", action="store_true", help="Print all test results as JSON"
    )
    args = cli.parse_args(argv)
    server = args.port is not None or args.socket is not None
    if not (args.model or args.save_template or server):
        cli.error("Choose --model, --save-template, --port or --socket.")
    if args.full_hash and not args.model:
        cli.error("--full-hash requires --model.")
    if (args.with_key or args.quick) and not server:
        cli.error("--with-key and --quick require --port or --socket.")
    result = {}
    code = 0
    with zipfile.ZipFile(sys.argv[0]) as archive:
        if args.model:
            builds = json.loads(archive.read("checks.json"))["builds"]
            matches = identify(args.model, builds, args.full_hash)
            result.update(
                method="size, header and whole-file SHA-256"
                if args.full_hash
                else "size and header SHA-256 only",
                candidates=[describe(b) for b in matches],
            )
            if not matches:
                code = 1
        if server:
            key = os.environ.get("NEMO_CHECK_API_KEY", "") if args.with_key else None
            post = endpoint(args.port, args.socket, key)
            run = evaluate(post, json.loads(archive.read("cases.json")), args.quick)
            result["server"] = run
            if run["matches"] != run["requests"]:
                code = 1
        if args.save_template:
            extract(archive, args.save_template)
            result["template_saved"] = True
    if args.json:
        print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    else:
        display(result)
    return code


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except FileExistsError:
        sys.exit(
            "Choose a new folder for the template. No existing files were replaced."
        )
    except (OSError, http.client.HTTPException, zipfile.BadZipFile) as exc:
        sys.exit(
            f"{type(exc).__name__}. Check the archive, path and local llama-server."
        )
    except ValueError as exc:
        sys.exit(str(exc))
