"""Read the context limit of a running llama-server or a saved startup log."""

from __future__ import annotations

import argparse
import http.client
import json
import re
import sys
from pathlib import Path

MAXIMUM = 4 * 1024**2
TOP = 2**31 - 1
VERSION = "llama-slots-v1"


def check(ok, text="Use a complete log from one loaded llama-server instance."):
    if not ok:
        raise ValueError(text)


def limit(value, ceiling=TOP, minimum=1):
    check(
        type(value) is int and minimum <= value <= ceiling,
        "Invalid token or slot count.",
    )
    return value


def settings(pool, sequence, train, slots, slot, unified):
    limit(slots, 4096)
    limit(slot)
    for value in (pool, sequence, train):
        if value is not None:
            limit(value)
            check(slot <= value)
    check(unified is None or type(unified) is bool)
    if pool is not None and sequence is not None and unified is not None:
        check(
            pool == sequence * (1 if unified else slots),
            "Allocation and slot counts disagree. Check for multiple startups.",
        )
    if pool is not None and unified is False:
        check(slot * slots <= pool)
    return {
        "format": VERSION,
        "pool": pool,
        "sequence": sequence,
        "train": train,
        "slots": slots,
        "slot": slot,
        "unified": unified,
    }


def direct(props, api):
    check(
        props.get("role") != "router" and not props.get("is_sleeping"),
        "Use one loaded model. A router or sleeping server has no confirmed active slot.",
    )
    check(len(api["data"]) == 1, "Use a direct single-model llama-server.")
    info = api["data"][0]["meta"]
    slots = props["total_slots"]
    slot = props["default_generation_settings"]["n_ctx"]
    check(
        limit(info["n_ctx"]) == slot, "The two endpoints disagree about the slot size."
    )
    return settings(None, None, info["n_ctx_train"], slots, slot, None)


def startup(text):
    """Match only known numeric startup fields, never prompts or paths."""
    check(len(text.encode()) <= MAXIMUM, "Use a startup excerpt up to 4 MiB.")
    text = re.sub(r"\x1b\[[\d;]*m", "", text)
    lines = [line.strip() for line in text.splitlines() if len(line) <= 8192]
    fields = {}
    pattern = re.compile(
        r"\b(llama_context|print_info):\s+(n_seq_max|n_ctx|n_ctx_seq|n_ctx_train|kv_unified)\s*=\s*(\d{1,10}|true|false)$"
    )
    final = re.compile(
        r"\binitializing, n_slots = (\d{1,4}), n_ctx_slot = (\d{1,10}), kv_unified = '(true|false)'$"
    )
    pairs = []
    for line in lines:
        hit = pattern.search(line)
        if hit:
            section, name, value = hit.groups()
            check((name == "n_ctx_train") == (section == "print_info"))
            check(
                name not in fields, "Found several startup blocks. Use one model load."
            )
            if name == "kv_unified":
                check(value in ("true", "false"))
                fields[name] = value == "true"
            else:
                check(value.isascii() and value.isdigit())
                fields[name] = limit(int(value))
        if "initializing, n_slots =" in line:
            hit = final.search(line)
            check(hit and not pairs, "Use one final slot initialization line.")
            pairs.append(hit.groups())
    check(pairs, "Include the line with initializing, n_slots and n_ctx_slot.")
    count, slot, shared = pairs[0]
    slots = int(count)
    unified = shared == "true"
    check(
        fields.get("n_seq_max", slots) == slots
        and fields.get("kv_unified", unified) == unified,
        "The context and slot lines disagree. Use one complete startup block.",
    )
    return settings(
        fields.get("n_ctx"),
        fields.get("n_ctx_seq"),
        fields.get("n_ctx_train"),
        slots,
        int(slot),
        unified,
    )


def read_endpoint(port, route):
    # No proxy settings, cookies, credentials, POSTs or redirects.
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("GET", route)
        response = conn.getresponse()
        check(
            response.status == 200,
            f"HTTP {response.status} for {route}. Try --log with a saved startup log.",
        )
        body = response.read(MAXIMUM + 1)
        check(
            len(body) <= MAXIMUM, "Server response too large. Try a short startup log."
        )
        obj = json.loads(body)
        check(type(obj) is dict)
        return obj
    finally:
        conn.close()


def describe(info, reply):
    n, count, pool = info["slot"], info["slots"], info["pool"]
    units = "slot" if count == 1 else "slots"
    print(
        f"{count:,} {units}. The request limit is {n:,} positions, including the template and reply."
    )
    if info["train"]:
        print(f"Model training context {info['train']:,}.")
    if info["unified"] is None:
        print(
            "The API does not establish how the slots share memory. Read a startup log with --log to check."
        )
    elif info["unified"]:
        if pool is None:
            print("Shared KV. Include the llama_context lines to see the pool size.")
        else:
            print(f"Shared KV pool {pool:,}.")
            if n * count > pool:
                print(
                    f"Filling all {count} slots to {n:,} with independent prompts would exceed the shared pool."
                )
    else:
        print(
            ("One KV stream." if count == 1 else "Separate KV streams.")
            + (f" Total allocation {pool:,} positions." if pool else "")
        )
    room = n - reply - 1
    if room > 0:
        print(
            f"One request can budget {room:,} input tokens with {reply:,} for output and one spare position."
        )
    else:
        print(f"No input room with {reply:,} output tokens and one spare position.")
    if pool and info["unified"] and count > 1:
        budget = min(n, pool // count) - reply - 1
        print(
            f"With every slot active, equal shares would allow {max(0, budget):,} input tokens each. The server may allocate them unevenly."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--log", type=Path, help="Local UTF-8 startup log, or - for stdin"
    )
    source.add_argument(
        "--port",
        type=int,
        help="Read /props and /v1/models from one server on 127.0.0.1",
    )
    parser.add_argument(
        "--reply",
        type=int,
        default=512,
        help="Output budget for the text summary (default 512)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print only the observed slot and context fields",
    )
    args = parser.parse_args()
    try:
        limit(args.reply)
        if args.log is not None:
            if str(args.log) == "-":
                data = sys.stdin.buffer.read(MAXIMUM + 1)
            else:
                with args.log.open("rb") as file:
                    data = file.read(MAXIMUM + 1)
            check(len(data) <= MAXIMUM, "Use a startup excerpt up to 4 MiB.")
            info = startup(data.decode("utf-8-sig"))
        else:
            port = limit(args.port, 65535)
            props = read_endpoint(port, "/props")
            check(
                props.get("role") != "router" and not props.get("is_sleeping"),
                "Use one active server. Try --log.",
            )
            info = direct(props, read_endpoint(port, "/v1/models"))
    except (OSError, http.client.HTTPException):
        parser.exit(
            2, "Could not read the local file or server. Check the path or port.\n"
        )
    except (
        AttributeError,
        KeyError,
        TypeError,
        IndexError,
        UnicodeError,
        json.JSONDecodeError,
        RecursionError,
    ):
        parser.exit(
            2, "Unknown server or log format. Use b13638 and one loaded model.\n"
        )
    except ValueError as exc:
        parser.exit(2, f"{exc}\n")
    if args.json:
        print(json.dumps(info, allow_nan=False, sort_keys=True))
    else:
        describe(info, args.reply)


if __name__ == "__main__":
    main()
