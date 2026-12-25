"""Count a three-code prompt with your own llama-server. Add --run for one reply."""

from __future__ import annotations

import argparse
import http.client
import json
import secrets
import sys
import time
from pathlib import Path

if not hasattr(__loader__, "archive"):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe

lp = probe.lp
CHAT = "/v1/chat/completions"
COUNT = CHAT + "/input_tokens"
MAX_DATA = 2 << 20
PUBLISHED = (2048, 130560, 500000, 1000000)


def integer(x, name, minimum=1, maximum=2**31 - 1):
    lp.require(type(x) is int and minimum <= x <= maximum, f"Check {name}.")
    return x


class Server:
    """Direct loopback only. No proxy settings, redirects, file uploads or retries."""

    def __init__(self, port, timeout):
        self.port = port
        self.timeout = timeout

    def request(self, path, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)
        try:
            if body is None:
                conn.request("GET", path)
            else:
                conn.request(
                    "POST",
                    path,
                    json.dumps(body).encode(),
                    {"Content-Type": "application/json"},
                )
            response = conn.getresponse()
            lp.require(
                response.status == 200,
                f"{path} returned HTTP {response.status}. Use a recent llama-server with one model loaded.",
            )
            data = response.read(MAX_DATA + 1)
            lp.require(len(data) <= MAX_DATA, f"{path} response too large.")
            obj = json.loads(data)
            lp.require(isinstance(obj, dict), f"Invalid response from {path}.")
            return obj
        finally:
            conn.close()


def payload(text, reply):
    return {
        "messages": [{"role": "user", "content": text}],
        "max_tokens": reply,
        "temperature": 0,
        "stream": False,
        "reasoning_effort": "low",
        "cache_prompt": False,
    }


def plan(server, args):
    settings = server.request("/props")["default_generation_settings"]
    available = integer(settings["n_ctx"], "the server's slot size")
    if args.ctx is not None:
        lp.require(
            args.ctx <= available,
            f"Requested {args.ctx:,} positions but this slot has {available:,}. Increase -c or lower --ctx.",
        )
    total = args.ctx or (available if args.published else min(available, 2048))
    allowed = total - args.reply
    lp.require(
        allowed > 0,
        "Allow space for the prompt. Increase the slot size or lower --reply.",
    )
    seed = args.seed if args.seed is not None else secrets.randbits(32)

    def measure(text):
        count = server.request(COUNT, payload(text, args.reply))["input_tokens"]
        return integer(count, "the server's input token count")

    if args.published:
        text, metadata = probe.example(args.published)
        expected = metadata["expected"]
        rows = metadata["records"]
        seed = None
        count = measure(text)
        lp.require(
            count <= allowed,
            f"The fixed prompt needs {count:,} input + {args.reply:,} reply tokens. This slot has {total:,}. Increase -c or lower --reply.",
        )
    else:
        # Keep the largest safe register seen. Tokenizers differ in how they split digits.
        best = None
        rows = 8
        baseline = None
        tried = set()
        for _ in range(7):
            if rows in tried:
                break
            tried.add(rows)
            text, expected, _ = lp.register(rows, 0, seed)
            count = measure(text)
            if count <= allowed and (best is None or count > best[0]):
                best = (count, rows, text, expected)
                if allowed - count < 12:
                    break
            if baseline is None:
                lp.require(
                    best is not None,
                    "Even eight rows do not fit. Increase -c and --ctx, or lower --reply.",
                )
                baseline = count
                rows = min(80, 8 + max(1, (allowed - count) // 10))
            else:
                cost = max(1, (count - baseline) / (rows - 8))
                rows = max(
                    9,
                    min(
                        lp.MAX // 10,
                        rows + int((allowed - count) / cost) - int(count > allowed),
                    ),
                )
        count, rows, text, expected = best
    summary = {
        "format": "three-codes-v1",
        "published_prompt": args.published,
        "seed": seed,
        "records": rows,
        "prompt_sha256": lp.sha(text.encode()),
        "slot_tokens": available,
        "context_limit": total,
        "prompt_tokens": count,
        "reply_cap": args.reply,
    }
    return summary, payload(text, args.reply), expected


def score(data, expected, summary):
    used = data["usage"]
    actual = integer(used["prompt_tokens"], "reported prompt usage")
    lp.require(
        actual == summary["prompt_tokens"],
        f"The counter reported {summary['prompt_tokens']:,} tokens but the server used {actual:,}. No score.",
    )
    n = integer(
        used["completion_tokens"], "reported output usage", 0, summary["reply_cap"]
    )
    choices = data["choices"]
    lp.require(
        isinstance(choices, list) and len(choices) == 1, "Expected one response."
    )
    choice = choices[0]
    reason = choice["finish_reason"]
    lp.require(reason in ("stop", "length"), "Unexpected finish reason. No score.")
    message = choice["message"]
    lp.require(
        message.get("role") == "assistant" and not message.get("tool_calls"),
        "Expected a plain assistant reply.",
    )
    text = message["content"]
    if text is None and (reason == "length" or message.get("reasoning_content")):
        text = ""
    lp.require(
        isinstance(text, str) and len(text.encode()) <= 65536,
        "Expected at most 64 KiB of final text.",
    )
    return dict(
        lp.grade(text, expected),
        generated_tokens=n,
        finish=reason,
        final_answer=bool(text.strip()),
    )


def compare(server, reply):
    """Count even overlong inputs without requesting text generation."""
    slot = integer(
        server.request("/props")["default_generation_settings"]["n_ctx"],
        "the server's slot size",
    )
    rows = []
    for n in PUBLISHED:
        text, metadata = probe.example(n)
        count = integer(
            server.request(COUNT, payload(text, reply))["input_tokens"],
            "the server's input token count",
        )
        rows.append(
            {
                "published_prompt": n,
                "prompt_tokens": count,
                "prompt_sha256": metadata["prompt_sha256"],
                "fits": count + reply <= slot,
            }
        )
    return {
        "format": "three-codes-counts-v1",
        "slot_tokens": slot,
        "reply_cap": reply,
        "counts": rows,
    }


def check_server(server, args):
    if args.compare:
        return compare(server, args.reply)
    summary, body, expected = plan(server, args)
    if args.run:
        started = time.monotonic()
        result = server.request(CHAT, body)
        summary["seconds"] = round(time.monotonic() - started, 3)
        summary.update(score(result, expected, summary))
    return summary


def describe(summary):
    d = summary
    if "counts" in d:
        print(
            f"Count only. Slot {d['slot_tokens']:,} positions, reserving {d['reply_cap']:,} for the reply."
        )
        print("Puli input     Local count    Fits")
        for row in d["counts"]:
            print(
                f"{row['published_prompt']:>10,}     {row['prompt_tokens']:>11,}    {'yes' if row['fits'] else 'no'}"
            )
        return
    prompt = d["prompt_tokens"]
    kind = (
        f"published {d['published_prompt']:,}"
        if d["published_prompt"]
        else f"seed {d['seed']}"
    )
    print(
        f"{d['records']:,} records ({kind}). The server counts {prompt:,} prompt tokens."
    )
    print(
        f"{prompt:,} input + {d['reply_cap']:,} reply <= {d['context_limit']:,} positions. Server slot {d['slot_tokens']:,}."
    )
    if "found" not in d:
        print("Count only. Add --run to request one reply.")
        return
    print(
        " · ".join(
            f"{key} {'found' if seen else 'missing'}"
            for key, seen in zip(lp.MARKS, d["found"], strict=True)
        )
    )
    if d["exact"]:
        result = "Exact answer"
    elif d["codes_in_order"]:
        result = "Right codes with extra text"
    elif not d["final_answer"]:
        result = "No final text"
    else:
        result = "No exact match"
    print(
        f"{result}. {d['generated_tokens']} generated tokens, {d['seconds']:g} s. Finish reason: {d['finish']}."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--port", type=int, default=8080, help="Local port on 127.0.0.1 (default 8080)"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--compare",
        action="store_true",
        help="Count the four published prompts, including 1M. Never generate a reply.",
    )
    mode.add_argument(
        "--ctx",
        type=int,
        help="Fit fresh rows within this many positions, including the reply (default 2048)",
    )
    mode.add_argument(
        "--published",
        type=int,
        choices=PUBLISHED,
        help="Use a fixed register from the Puli test, counted again by your server",
    )
    parser.add_argument(
        "--seed", type=int, help="Recreate a fresh register on the same setup"
    )
    parser.add_argument(
        "--reply",
        type=int,
        default=512,
        help="Allow up to this many tokens for reasoning and answer (default 512)",
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="Request exactly one completion if the prompt fits",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print JSON without prompts, replies or model paths",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=900,
        help="Socket timeout per operation, in seconds (default 900)",
    )
    args = parser.parse_args()
    if args.compare and (args.run or args.seed is not None):
        parser.error(
            "--compare counts only the four fixed inputs. Omit --run and --seed."
        )
    if args.published and args.seed is not None:
        parser.error("--published uses a fixed seed.")
    try:
        integer(args.port, "--port", 1, 65535)
        integer(args.timeout, "--timeout", 1, 86400)
        integer(args.reply, "--reply", 1, 65536)
        if args.ctx is not None:
            integer(args.ctx, "--ctx", 128, lp.MAX)
        if args.seed is not None:
            integer(args.seed, "--seed", 0, 2**32 - 1)
        if args.run:
            print(
                "Requesting one reply from your local llama-server if the synthetic prompt fits.",
                file=sys.stderr,
            )
        summary = check_server(Server(args.port, args.timeout), args)
    except (OSError, http.client.HTTPException):
        parser.exit(
            2,
            f"Connection failed on 127.0.0.1:{args.port}. Check llama-server. No retry.\n",
        )
    except (
        KeyError,
        IndexError,
        TypeError,
        AttributeError,
        json.JSONDecodeError,
        UnicodeError,
        RecursionError,
    ):
        parser.exit(
            2,
            "Unexpected response. Use a recent llama-server with one model loaded. No score.\n",
        )
    except ValueError as error:
        parser.exit(2, f"{error}\n")
    if args.json:
        print(json.dumps(summary, allow_nan=False, sort_keys=True))
    else:
        describe(summary)


if __name__ == "__main__":
    main()
