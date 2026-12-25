"""Check a local llama-server with synthetic calls. Never execute a tool."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import socket
import sys
from pathlib import Path

ASK = "Call preview again with exactly the same arguments as before. Do not write a message."


def fixtures():
    return json.loads((Path(__file__).parent / "cases.json").read_bytes())


class UnixClient(http.client.HTTPConnection):
    def __init__(self, path):
        super().__init__("localhost", timeout=180)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


def post(options, endpoint, body):
    # No proxy discovery, authentication, cookies, fallback URLs or redirects.
    client = (
        UnixClient(options.socket)
        if options.socket
        else http.client.HTTPConnection("127.0.0.1", options.port, timeout=180)
    )
    try:
        client.request(
            "POST",
            endpoint,
            json.dumps(body, ensure_ascii=False).encode(),
            {"Content-Type": "application/json"},
        )
        response = client.getresponse()
        if response.status != 200:
            raise ValueError(f"{endpoint} returned HTTP {response.status}")
        raw = response.read(256001)
        if len(raw) > 256000:
            raise ValueError("The response exceeds 256 KB")
        return json.loads(raw)
    finally:
        client.close()


def extract(prompt):
    start = prompt.rfind("<tool_call>")
    end = prompt.find("</tool_call>", start)
    if start < 0 or end < 0:
        raise ValueError("No complete XML-style tool call in the rendered prompt")
    call = prompt[start : end + len("</tool_call>")]
    if call.count("<function=preview>") != 1:
        raise ValueError("Expected the saved preview call")
    return call


def exact(expected, calls):
    if len(calls) != 1 or calls[0].get("name") != "preview":
        return False
    try:
        want = json.dumps(json.loads(expected), sort_keys=True)
        got = json.dumps(json.loads(calls[0]["arguments"]), sort_keys=True)
        return want == got
    except (ValueError, TypeError, KeyError):
        return False


def probe(options, name, request):
    prompt = post(options, "/apply-template", request)["prompt"]
    call = extract(prompt)
    original = request["messages"][1]["tool_calls"][0]["function"]["arguments"]
    row = {
        "case": name,
        "thinking": request["chat_template_kwargs"]["enable_thinking"],
        "expected": original,
        "rendered": call,
        "call_sha256": hashlib.sha256(call.encode()).hexdigest(),
    }
    if options.generate:
        messages = [*request["messages"][:-1], {"role": "user", "content": ASK}]
        generation = {
            **request,
            "messages": messages,
            "model": options.model,
            "stream": False,
            "temperature": 0,
            "seed": 108,
            "max_tokens": 260,
            "cache_prompt": False,
        }
        output = post(options, "/v1/chat/completions", generation)
        choice = output["choices"][0]
        calls = [
            {
                "name": item["function"]["name"],
                "arguments": item["function"]["arguments"],
            }
            for item in (choice["message"].get("tool_calls") or [])
        ]
        row.update(
            calls=calls,
            exact=exact(original, calls),
            finish_reason=choice.get("finish_reason"),
        )
    return row


def main():
    cases = fixtures()
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group()
    target.add_argument(
        "--port", default=8080, type=int, help="Local IPv4 port (default 8080)"
    )
    target.add_argument("--socket", help="Local Unix socket path")
    parser.add_argument(
        "--case", choices=list(cases), help="Choose one input instead of all 22"
    )
    parser.add_argument(
        "--thinking", action="store_true", help="Set enable_thinking to true"
    )
    parser.add_argument(
        "--generate",
        action="store_true",
        help="Also ask a loaded model to repeat each call (up to 260 tokens each)",
    )
    parser.add_argument(
        "--model", default="test", help="Local model alias for --generate"
    )
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or (args.socket and not hasattr(socket, "AF_UNIX")):
        parser.error("Choose an available local port or Unix socket")
    if args.generate and (
        not args.model or len(args.model) > 160 or any(ord(c) < 32 for c in args.model)
    ):
        parser.error("Specify a local model alias")
    seen = matches = 0
    for name, body in cases.items():
        if args.case and args.case != name:
            continue
        body["chat_template_kwargs"]["enable_thinking"] = args.thinking
        try:
            row = probe(args, name, body)
        except (
            OSError,
            ValueError,
            KeyError,
            IndexError,
            TypeError,
            http.client.HTTPException,
        ) as e:
            reason = str(e) if type(e) is ValueError else type(e).__name__
            sys.exit(
                f"Stopped at {name}. Check the local llama-server and template. {reason}"
            )
        print(json.dumps(row, ensure_ascii=True, allow_nan=False), flush=True)
        seen += 1
        matches += int(row.get("exact", False))
    print(f"Rendered {seen} calls. No tool ran.", file=sys.stderr)
    if args.generate:
        print(f"Exact repeats {matches}/{seen}.", file=sys.stderr)


if __name__ == "__main__":
    main()
