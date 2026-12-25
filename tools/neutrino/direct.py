"""Compare a raw completion with eight short chats using the b13638 parser fix.

The synthetic questions contain no private data. No network or weight download.
Powered by Neutrino, Fermion Research.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import shutil
import time
from pathlib import Path

import smoke

EXTRA = ["--chat-template-kwargs", '{"add_generation_prompt":false}']


def raw_check(sock, reference):
    key, turns, expected = smoke.EXAMPLES[0]
    text = smoke.request(sock, "/apply-template", {"messages": smoke.messages(turns)})[
        "prompt"
    ]
    ids = smoke.request(
        sock,
        "/tokenize",
        {"content": text, "add_special": False, "parse_special": True},
    )["tokens"]
    smoke.require(
        smoke.fingerprint(text, ids) == reference[key] and ids[-2:] == [200001, 200004],
        "input",
    )
    answer = smoke.request(
        sock,
        "/completion",
        {
            "prompt": ids,
            "temperature": 0,
            "seed": 42,
            "cache_prompt": True,
            "n_predict": 12,
            "return_tokens": True,
        },
    )
    content = answer["content"].strip()
    tokens = answer["tokens"]
    smoke.require(len(content) <= 1024 and len(tokens) <= 12, "unexpected raw output")
    expected_ids = smoke.request(
        sock,
        "/tokenize",
        {"content": expected, "add_special": False, "parse_special": False},
    )["tokens"]
    plain = list(tokens)
    # The model can close the message (200010) before ending sampling (200006).
    for marker in (200006, 200010):
        if plain and plain[-1] == marker:
            plain.pop()
    return {
        "case": key,
        "prompt_tokens": len(ids),
        "generated_ids": tokens,
        "expected_text_ids": expected_ids,
        "plain_ids_match": plain == expected_ids,
        "finish": answer.get("stop_type"),
        "text_exact": content == expected,
        "trimmed_answer_sha256": hashlib.sha256(content.encode()).hexdigest(),
    }


def run(binary, model, report):
    smoke.require(model.stat().st_size == 18_648_080_320, "Check the file size")
    with model.open("rb") as f:
        smoke.require(
            hashlib.sha256(f.read(11_999_872)).hexdigest() == smoke.HEADER,
            "Check the header",
        )
    smoke.require(not report.exists(), "Use a new report path")
    path = report.with_suffix(report.suffix + ".raw")
    smoke.require(not path.exists(), "Use a new report path")
    print(smoke.CREDIT, flush=True)
    records = []
    start = time.monotonic()
    original = list(smoke.SERVER)
    smoke.SERVER.extend(EXTRA)
    try:
        flags = list(smoke.SERVER)
        with smoke.serve(binary, model) as sock:
            startup = round(time.monotonic() - start, 3)
            print("Server ready", startup, "seconds", flush=True)
            reference = smoke.check_inputs(sock)
            print("All rendered prompts and token IDs match", flush=True)
            raw = raw_check(sock, reference)
            with path.open("x") as f:
                json.dump(raw, f, indent=2, allow_nan=False)
                f.write("\n")
            print(
                "Raw arithmetic matched",
                raw["plain_ids_match"],
                "visible match",
                raw["text_exact"],
                flush=True,
            )
            for key, turns, expected in smoke.EXAMPLES:
                result = smoke.complete(sock, key, turns, expected, reference[key])
                records.append(result)
                print(
                    key,
                    result["finish"],
                    "nonempty",
                    result["nonempty"],
                    "exact",
                    result["exact"],
                    flush=True,
                )
    finally:
        smoke.SERVER[:] = original
    doc = {
        "credit": smoke.CREDIT,
        "model": "Neutrino-2 Q5_0 based on Neutrino-2 by Fermion Research",
        "header_sha256": smoke.HEADER,
        "flags": flags,
        "template_and_ids_match": True,
        "raw": raw,
        "startup_seconds": startup,
        "seconds": round(time.monotonic() - start, 3),
        "linux_peak_server_rss_kib": resource.getrusage(
            resource.RUSAGE_CHILDREN
        ).ru_maxrss,
        "stream_matches_direct": records[0]["trimmed_answer_sha256"]
        == records[-1]["trimmed_answer_sha256"],
        "results": records,
    }
    with report.open("x") as f:
        json.dump(doc, f, indent=2, allow_nan=False)
        f.write("\n")
    return doc


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("report", type=Path)
    cli.add_argument("--binary", default="llama-server")
    args = cli.parse_args()
    binary = shutil.which(args.binary)
    if not binary:
        cli.error("Pass --binary with a trusted llama-server path.")
    run(Path(binary).resolve(), args.model.resolve(), args.report)
