"""Check which synthetic history markers reach a local llama.cpp prompt."""

import argparse
import hashlib
import http.client
import json
import socket
import sys

NOTES = ("PastNoteXa71", "ChainNoteYb62", "ChainNoteZc53")
ARGS = ("NorthTagJd44", "SouthTagKe35")
RESULTS = ("NorthResultLf26", "SouthResultMg17")


def fixture(boundary, history, thinking):
    """Two calls after the last user instruction, plus an older exchange."""
    tool = {
        "type": "function",
        "function": {
            "name": "lookup", "description": "Look up a test label.",
            "parameters": {
                "type": "object", "properties": {"tag": {"type": "string"}}, "required": ["tag"]
            }
        },
    }
    messages = [
        {"role": "user", "content": "What label comes first?"},
        {"role": "assistant", "content": "North.", "reasoning_content": NOTES[0]},
        {"role": "user", "content": "Look up the two labels."},
    ]
    for i, call_id in enumerate(("LabelWX01", "LabelWX02")):
        messages.extend([
            {
                "role": "assistant", "content": "", "reasoning_content": NOTES[i + 1],
                "tool_calls": [{
                    "id": call_id, "type": "function",
                    "function": {"name": "lookup", "arguments": json.dumps({"tag": ARGS[i]})},
                }],
            },
            {"role": "tool", "tool_call_id": call_id, "content": RESULTS[i]},
        ])
    if history == "omit_last":
        del messages[-2]["reasoning_content"]
    elif history == "omit_all":
        for message in messages:
            message.pop("reasoning_content", None)
    if boundary == "next_user":
        messages.extend([
            {"role": "assistant", "content": "I found both labels."},
            {"role": "user", "content": "Now name the first one."},
        ])
    body = {"messages": messages, "tools": [tool]}
    if thinking != "default":
        body["chat_template_kwargs"] = {"enable_thinking": thinking == "on"}
    return body


class LocalSocket(http.client.HTTPConnection):
    def __init__(self, path):
        super().__init__("localhost", timeout=15)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


def apply(body, port, path):
    conn = LocalSocket(path) if path else http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    try:
        conn.request("POST", "/apply-template", json.dumps(body).encode(), {"Content-Type": "application/json"})
        response = conn.getresponse()
        data = response.read(256 * 1024 + 1)
        if response.status != 200 or len(data) > 256 * 1024:
            raise ValueError("Check the server response.")
        prompt = json.loads(data)["prompt"]
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("Expected a text prompt.")
        return prompt
    finally:
        conn.close()


def matrix(mode="all"):
    for thinking in (("default", "off", "on") if mode == "all" else (mode,)):
        for boundary in ("after_tool", "next_user"):
            for history in ("full", "omit_last", "omit_all"):
                yield boundary, history, thinking


def measure(query, mode="all"):
    for boundary, history, thinking in matrix(mode):
        body = fixture(boundary, history, thinking)
        prompt = query(body)
        yield {
            "boundary": boundary, "history": history, "enable_thinking": thinking,
            "notes": [prompt.count(s) for s in NOTES],
            "arguments": [prompt.count(s) for s in ARGS],
            "results": [prompt.count(s) for s in RESULTS],
            "prompt_bytes": len(prompt.encode()),
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--port", type=int, default=8080, help="Local port on 127.0.0.1 (default 8080)")
    source.add_argument("--socket", help="Local Unix socket instead of a port")
    source.add_argument("--fixtures", action="store_true", help="Print requests without using the server")
    parser.add_argument("--thinking", choices=("all", "default", "off", "on"), default="default")
    args = parser.parse_args()
    if not 0 < args.port <= 65535:
        parser.error("Choose a port between 1 and 65535.")
    if args.fixtures:
        for case in matrix(args.thinking):
            print(json.dumps(fixture(*case)))
        return
    try:
        results = list(measure(lambda body: apply(body, args.port, args.socket), args.thinking))
    except (OSError, ValueError, UnicodeError, KeyError, TypeError, RecursionError, http.client.HTTPException):
        sys.exit("Cannot format the fixtures. Check the local endpoint, tool support and template settings.")
    for row in results:
        print(json.dumps(row, separators=(",", ":")))


if __name__ == "__main__":
    main()
