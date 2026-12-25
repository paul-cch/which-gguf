"""Run eight short questions and a streamed repeat on a local Puli server."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import re
import sys
import time

CREDIT = "Powered by Loyal Puli 1.5 by Loyal (https://loyal.ai)"
CHAT = "/v1/chat/completions"
MAX_BODY = 2 << 20
CAP = 256
# Same question text and normalization as tools/puli/probe.py.
CASES = (
    ("addition", "What is 17 + 25? Reply with just the number.", "42"),
    ("copy", "Return only the code between the brackets. [K7Q9]", "K7Q9"),
    ("capital", "What is the capital of Japan? One word.", "Tokyo"),
    ("spanish", "Escribe el número 7 con letras en español. Solo la palabra.", "siete"),
    (
        "quantity",
        "Each box holds 3 apples. How many apples are in 4 full boxes? Reply with the number.",
        "12",
    ),
    ("field", 'Return just the id from {"year": 2025, "id": 391, "count": 8}.', "391"),
    ("color", "What color is #0000FF in English? Reply with one word.", "blue"),
    (
        "sort",
        "Sort these numbers from smallest to largest. Use commas only. 8,2,5",
        "2,5,8",
    ),
)


def normalize(text):
    return re.sub(r"\s*,\s*", ",", text.strip().casefold().removesuffix(".")).strip()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def request(port, route, body, timeout):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        if body is None:
            conn.request("GET", route)
        else:
            conn.request(
                "POST", route, json.dumps(body), {"Content-Type": "application/json"}
            )
        response = conn.getresponse()
        require(response.status == 200, f"HTTP {response.status} for {route}.")
        require(
            response.getheader("X-Model-Credit") == CREDIT,
            "Check the port. Start the server with ./puli --server.",
        )
        data = response.read(MAX_BODY + 1)
        require(len(data) <= MAX_BODY, "Server response too large.")
        return data
    finally:
        conn.close()


def parse(data, stream):
    if not stream:
        return json.loads(data)
    chunks = [
        line[5:].strip() for line in data.splitlines() if line.startswith(b"data:")
    ]
    require(chunks and chunks[-1] == b"[DONE]", "The stream ended early.")
    parts = []
    finish = None
    usage = None
    for line in chunks[:-1]:
        event = json.loads(line)
        if event.get("usage"):
            usage = event["usage"]
        if event.get("choices"):
            (choice,) = event["choices"]
            delta = choice["delta"]
            require(not delta.get("tool_calls"), "Unexpected tool call.")
            text = delta.get("content")
            if text is not None:
                require(
                    isinstance(text, str) and finish is None,
                    "Unexpected stream content.",
                )
                parts.append(text)
            if choice.get("finish_reason"):
                require(finish is None, "More than one finish event.")
                finish = choice["finish_reason"]
    return {
        "choices": [{"message": {"content": "".join(parts)}, "finish_reason": finish}],
        "usage": usage,
    }


def score(data, expected, count):
    (choice,) = data["choices"]
    reason = choice["finish_reason"]
    msg = choice["message"]
    require(
        reason in ("stop", "length") and not msg.get("tool_calls"),
        "Unexpected finish reason.",
    )
    text = msg["content"]
    if text is None:
        text = ""
    require(isinstance(text, str), "Expected plain text.")
    used = data["usage"]
    tokens = used["completion_tokens"]
    require(type(tokens) is int and 0 <= tokens <= CAP, "Invalid completion count.")
    require(
        type(count) is int and count > 0 and used["prompt_tokens"] == count,
        "Input token counts differ.",
    )
    return {
        "prompt_tokens": count,
        "completion_tokens": tokens,
        "finish": reason,
        "answered": bool(text.strip()),
        "matched": normalize(text) == normalize(expected),
        "final_sha256": hashlib.sha256(text.encode()).hexdigest(),
    }


def check(port, timeout):
    health = json.loads(request(port, "/health", None, timeout))
    require(
        health.get("status") == "ok", "Wait for the local server to finish loading."
    )
    props = json.loads(request(port, "/props", None, timeout))
    context = props["default_generation_settings"]["n_ctx"]
    require(type(context) is int and context > 0, "Invalid server context.")
    rows = []
    for index, (case, prompt, answer) in enumerate((*CASES, CASES[0])):
        stream = index == len(CASES)
        body = {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "seed": 44,
            "stream": stream,
            "cache_prompt": False,
            "max_tokens": CAP,
            "chat_template_kwargs": {"reasoning_effort": "low"},
        }
        if stream:
            body["stream_options"] = {"include_usage": True}
        count = json.loads(request(port, CHAT + "/input_tokens", body, timeout))[
            "input_tokens"
        ]
        require(
            type(count) is int and 0 < count <= context - CAP,
            "This prompt and reply exceed the slot size.",
        )
        start = time.monotonic()
        raw = request(port, CHAT, body, timeout)
        seconds = round(time.monotonic() - start, 3)
        result = score(parse(raw, stream), answer, count)
        row = dict(case=case, stream=stream, elapsed_seconds=seconds, **result)
        rows.append(row)
        label = case + (" (stream)" if stream else "")
        verdict = (
            "match" if row["matched"] else "different" if row["answered"] else "empty"
        )
        print(
            f"{label}  {verdict}  {row['finish']}  {seconds:.2f} s",
            file=sys.stderr,
            flush=True,
        )
    return {
        "credit": CREDIT,
        "context": context,
        "reply_cap": CAP,
        "effort": "low",
        "temperature": 0,
        "short_matches": sum(x["matched"] for x in rows[:-1]),
        "short_questions": len(CASES),
        "stream_matches": rows[-1]["matched"],
        "results": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--port", type=int, default=8080, help="Local server port (default 8080)"
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="Socket timeout per request, in seconds",
    )
    opts = parser.parse_args()
    if not 1 <= opts.port <= 65535 or not 1 <= opts.timeout <= 86400:
        parser.error("Use a port from 1 to 65535 and a timeout from 1 to 86400.")
    print(CREDIT, file=sys.stderr)
    try:
        summary = check(opts.port, opts.timeout)
    except (OSError, http.client.HTTPException):
        parser.exit(
            2,
            f"Connection failed on 127.0.0.1:{opts.port}. Check the server and port.\n",
        )
    except (KeyError, AttributeError, TypeError, UnicodeError, json.JSONDecodeError):
        parser.exit(2, "Unexpected server response. Use the included Puli build.\n")
    except ValueError as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
