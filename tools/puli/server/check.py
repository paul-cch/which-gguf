"""Run three fixed local Chat Completions requests and report counts, without saving answers."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import sys

MODELS = {"loyal-puli-30b": "Loyal Puli 30B", "loyal-puli-1.5-30b": "Loyal Puli 1.5"}
FIRST = {"role": "user", "content": "What is 17 + 25? Reply with just the number."}
HISTORY = [
    {"role": "system", "content": "Give a one-word answer."},
    {"role": "user", "content": "What is the capital of Italy?"},
    {"role": "assistant", "content": "Rome"},
    {"role": "user", "content": "And Japan?"},
]


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def request(port, key, path, body=None, *, status=200):
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=1800)
    try:
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = "Bearer " + key
        client.request(
            "POST" if body is not None else "GET",
            path,
            None if body is None else json.dumps(body),
            headers,
        )
        with client.getresponse() as r:
            require(
                r.status == status, f"Unexpected response at {path}, HTTP {r.status}"
            )
            credit = r.getheader("X-Model-Credit") or ""
            require(
                any(
                    name + " by Loyal (https://loyal.ai)" in credit
                    for name in MODELS.values()
                ),
                "Missing credit",
            )
            if status == 200 and body and body.get("stream"):
                require(
                    r.getheader("Content-Type", "").startswith("text/event-stream"),
                    "Expected a stream",
                )
                events = []
                for line in r:
                    if line == b"data: [DONE]\n":
                        return credit, events
                    if line.startswith(b"data: "):
                        events.append(json.loads(line[6:]))
                raise RuntimeError("The stream ended early")
            return credit, json.load(r)
    finally:
        client.close()


def check(port, key):
    credit, listing = request(port, key, "/v1/models")
    print(credit, file=sys.stderr, flush=True)
    (model,) = listing["data"]
    mid = model["id"]
    require(
        mid in MODELS
        and model["credit"] == credit
        and MODELS[mid] + " by Loyal (https://loyal.ai)" in credit,
        "Model mismatch",
    )
    path = "/v1/chat/completions"
    if key:
        require(
            request(port, None, "/v1/models", status=401)[0] == credit,
            "Missing credit on error",
        )
    payload = {
        "model": mid,
        "messages": [FIRST],
        "max_tokens": 16,
        "seed": 44,
        "temperature": 0,
    }
    rejection, bad = request(port, key, path, {**payload, "tools": []}, status=400)
    require(rejection == credit and "error" in bad, "Unsupported input was accepted")
    rows = []
    for case, history, stream, answer in (
        ("addition", [FIRST], False, "42"),
        ("addition", [FIRST], True, "42"),
        ("history", HISTORY, True, "Tokyo"),
    ):
        body = {**payload, "messages": history, "stream": stream}
        if stream:
            body["stream_options"] = {"include_usage": True}
        label, data = request(port, key, path, body)
        require(label == credit, "Unexpected credit")
        if stream:
            require(
                len({row["id"] for row in data}) == 1
                and all(row["model"] == mid for row in data)
                and data[0]["choices"][0]["delta"]["role"] == "assistant"
                and data[-1]["choices"] == [],
                "Bad stream structure",
            )
            text = "".join(
                row["choices"][0]["delta"].get("content", "") for row in data[:-1]
            )
            reason = data[-2]["choices"][0]["finish_reason"]
            usage = data[-1]["usage"]
        else:
            require(data["model"] == mid, "Unexpected model")
            text = data["choices"][0]["message"]["content"]
            reason, usage = data["choices"][0]["finish_reason"], data["usage"]
        n, m = usage["prompt_tokens"], usage["completion_tokens"]
        require(
            reason in ("stop", "length")
            and 0 < n
            and 1 <= m <= 16
            and usage["total_tokens"] == n + m <= model["context_window"]
            and text.strip(),
            "Invalid usage or empty answer",
        )
        rows.append(
            {
                "case": case,
                "stream": stream,
                "prompt": n,
                "completion": m,
                "reason": reason,
                "matched": text.strip().casefold().removesuffix(".")
                == answer.casefold(),
                "digest": hashlib.sha256(text.encode()).hexdigest(),
            }
        )
    same = {**rows[0], "stream": True} == rows[1]
    require(request(port, key, "/health")[1]["busy"] is False, "Server still busy")
    for row in rows:
        del row["digest"]
    return {
        "model": mid,
        "layout": model["layout"],
        "context": model["context_window"],
        "credit": credit,
        "checked_auth": bool(key),
        "stream_matches_direct": same,
        "results": rows,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=int, default=8123)
    print(json.dumps(check(cli.parse_args().port, os.getenv("PULI_API_KEY")), indent=2))
