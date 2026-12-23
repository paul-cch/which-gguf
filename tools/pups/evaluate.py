"""Two Pack of Pups GGUFs on stock llama.cpp. No outgoing model requests."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / folder) for folder in ("engram", "mtp")]
from quality import CORPUS, INPUTS, LENGTH, LOGIT_BYTES, VOCAB, WINDOWS, window_scores
from runtime import digest, peak, request, require, serve

LABELS = ("q2_k", "iq2_mix")
TABLE = 4_480_100_352
TOOLS = {
    "weather": {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    },
    "inventory": {
        "type": "function",
        "function": {
            "name": "lookup_stock",
            "description": "Look up stock for the exact item code.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
            },
        },
    },
}
# These test the mechanics of a local chat and a tool call. No tool is executed.
PROBES = [
    ("arithmetic", "What is 17 + 25? Reply with just the number.", "42"),
    ("copy", "Repeat this code exactly and say nothing else: AZ-5937", "AZ-5937"),
    ("french", "Quelle est la capitale du Japon ? Réponds par un seul mot.", "Tokyo"),
    (
        "json",
        'Only return JSON. Put the numbers 7, 2 and 5 in ascending order in an array under the key "ids".',
        {"ids": [2, 5, 7]},
    ),
    (
        "weather",
        "Use a tool to check the current weather in Lisbon.",
        {"city": "Lisbon"},
    ),
    (
        "inventory",
        "Use a tool to check stock for item code XE-719.",
        {"code": "XE-719"},
    ),
]


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
    ).hexdigest()


def match(kind, msg, expected):
    calls = msg.get("tool_calls") or []
    content = (msg.get("content") or "").strip()
    if kind in TOOLS:
        if len(calls) != 1 or calls[0].get("type") != "function":
            return False
        fn = calls[0].get("function") or {}
        if fn.get("name") != TOOLS[kind]["function"]["name"]:
            return False
        data = fn.get("arguments")
        if not isinstance(data, str):
            return False
    elif calls:
        return False
    elif kind == "json":
        data = content
    else:
        return content == expected
    try:
        return fingerprint(json.loads(data)) == fingerprint(expected)
    except (ValueError, TypeError):
        return False


def probe(server, model):
    results = []
    with serve(server, model, 2048, "f16", 0) as (sock, pid, _):
        for kind, prompt, answer in PROBES:
            payload = {
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "temperature": 0,
                "max_tokens": 96,
                "seed": 44,
                "cache_prompt": False,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            if kind in TOOLS:
                payload.update(tools=list(TOOLS.values()), tool_choice="auto")
            out = request(sock, "/v1/chat/completions", payload)
            (choice,) = out["choices"]
            msg = choice["message"]
            generated = int(out["usage"]["completion_tokens"])
            prompt_n = int(out["usage"]["prompt_tokens"])
            require(
                0 < generated <= 96 and 0 < prompt_n <= 1952, "Unexpected token count"
            )
            response = {
                "content": msg.get("content"),
                "functions": [c.get("function") for c in msg.get("tool_calls") or []],
            }
            finish = choice["finish_reason"]
            results.append(
                {
                    "probe": kind,
                    "prompt_tokens": prompt_n,
                    "generated": generated,
                    "finish": finish,
                    "matched": match(kind, msg, answer)
                    and finish == ("tool_calls" if kind in TOOLS else "stop"),
                    "response_sha256": fingerprint(response),
                }
            )
        memory = peak(pid)
    return {"results": results, "peak_kib": memory}


def capture(args, label, path, signature):
    data = args.private / (label + ".bin")
    meta = data.with_suffix(".json")
    if meta.exists():
        info = json.loads(meta.read_bytes())
        require(
            info["signature"] == signature and info["sha256"] == digest(data),
            "Changed logits",
        )
        return data, info
    require(not data.exists(), "An incomplete capture needs inspection")
    require(shutil.disk_usage(args.private).free > LOGIT_BYTES + 2**31, "Low space")
    argv = [args.predict, path, "-", str(TABLE), args.files / CORPUS, data]
    with data.with_suffix(".log").open("xb") as err:
        r = subprocess.run(
            argv, stdout=subprocess.PIPE, stderr=err, check=True, timeout=10800
        )
    lines = r.stdout.decode().splitlines()
    lazy, vocab, tokens, bos = map(int, lines[0].split())
    require(
        lazy == TABLE
        and vocab == VOCAB
        and bos == 0
        and tokens >= WINDOWS * LENGTH
        and len(lines) == WINDOWS + 1
        and data.stat().st_size == LOGIT_BYTES,
        "Wrong model or truncated capture",
    )
    for i, line in enumerate(lines[1:]):
        w, first, seconds = line.split()
        require(
            int(w) == i
            and int(first) == i * tokens // WINDOWS
            and 0 < float(seconds) < 10800,
            "Invalid window",
        )
    info = {"signature": signature, "sha256": digest(data), "tokens": tokens}
    save(meta, info)
    return data, info


def compare(original, trial):
    base, config = original
    test, other = trial
    require(config["tokens"] == other["tokens"], "Different tokenizers")
    rows = []
    with base.open("rb") as a, test.open("rb") as b:
        for i in range(WINDOWS):
            ids = np.fromfile(a, "<i4", LENGTH)
            require(
                ids.size == LENGTH
                and ids.min() >= 0
                and ids.max() < VOCAB
                and np.array_equal(ids, np.fromfile(b, "<i4", LENGTH)),
                "Unpaired text",
            )
            # Reverse the direction as well. The other model supplies the
            # reference for divergence, not a ground-truth prediction.
            start_a, start_b = a.tell(), b.tell()
            next_scores = window_scores(a, b, ids)
            a.seek(start_a)
            b.seek(start_b)
            base_scores = window_scores(b, a, ids)
            require(
                next_scores["top1_changes"] == base_scores["top1_changes"],
                "Asymmetric change count",
            )
            for label, result in zip(LABELS, (base_scores, next_scores), strict=True):
                require(
                    all(math.isfinite(v) and v >= 0 for v in result.values()),
                    "Invalid measurement",
                )
                rows.append(
                    {
                        "variant": label,
                        "window": i,
                        "start": i * config["tokens"] // WINDOWS,
                        "input_sha256": hashlib.sha256(ids.tobytes()).hexdigest(),
                        **result,
                    }
                )
        require(not a.read(1) and not b.read(1), "Trailing logits")
    return rows


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, sort_keys=True, allow_nan=False, indent=2)
        f.write("\n")


def validate(args):
    groups = json.loads(args.manifest.read_bytes())["models"]
    require(set(groups) == set(LABELS), "Different models")
    models = {}
    for label, parts in zip(LABELS, (4, 3), strict=True):
        files = groups[label]["files"]
        require(len(files) == parts, "Incomplete shard set")
        for i, row in enumerate(files, 1):
            name = row["path"]
            require(
                Path(name).name == name
                and name.endswith(f"-{i:05d}-of-{parts:05d}.gguf"),
                "Unexpected filename",
            )
            path = args.files / name
            require(
                path.stat().st_size == row["bytes"] and digest(path) == row["sha256"],
                "Check " + name,
            )
        models[label] = args.files / files[0]["path"]
    return models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--files",
        required=True,
        type=Path,
        help="Both GGUFs (seven parts) and wiki.test.raw",
    )
    parser.add_argument(
        "--manifest", type=Path, default=HERE.parents[1] / "data/pack-of-pups.json"
    )
    parser.add_argument(
        "--private", type=Path, required=True, help="Private directory with 11 GiB free"
    )
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("chat").add_argument("--server", type=Path, required=True)
    sub.add_parser("score").add_argument("--predict", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    args.private.mkdir(exist_ok=True, parents=True)
    models = validate(args)
    signature = {"inputs": digest(args.manifest), "source": digest(Path(__file__))}
    if args.action == "chat":
        signature["server"] = digest(args.server)
        target = args.private / "chat.json"
        require(not target.exists(), "Use a clean output directory")
        results = {}
        for label in reversed(LABELS):
            checkpoint = args.private / (label + "-chat.json")
            if checkpoint.exists():
                result = json.loads(checkpoint.read_bytes())
                require(result["signature"] == signature, "Different check")
            else:
                result = {"signature": signature, **probe(args.server, models[label])}
                save(checkpoint, result)
            results[label] = result
        save(target, results)
        return
    signature["predict"] = digest(args.predict)
    signature["corpus"] = digest(args.files / CORPUS)
    require(signature["corpus"] == INPUTS[CORPUS], "Unexpected WikiText split")
    target = args.private / "predictions.csv"
    require(not target.exists(), "Predictions already written")
    arms = [capture(args, name, models[name], signature) for name in LABELS]
    rows = compare(*arms)
    with target.open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    require(
        len(rows) == 32 and sum(r["predictions"] for r in rows) == 8192,
        "Unexpected sample size",
    )
    for path, _ in arms:
        path.unlink()


if __name__ == "__main__":
    main()
