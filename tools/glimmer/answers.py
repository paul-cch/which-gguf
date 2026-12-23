"""Paired ChartQA answers with Muse Glimmer 1.5 on stock llama.cpp."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision"))
import chartqa as qa

TEXT = "Muse-Glimmer-1.5-30B-IQ3_XXS.gguf"
TEXT_SHA = "f2e16f3fdda411b990fb04526c3515382f00a2fe6e30a0e3bfeeebdb2afc8f98"
PROJECTORS = {
    "int4": (
        "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf",
        "7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827",
    ),
    "compact": (
        "glimmer-compact.gguf",
        "3c7f1ba483ff00dd1e30f9a06be0c2dee7fc42b605d87d66b109f7a17dcf410c",
    ),
    "bf16": (
        "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf",
        "96ae317bb6741636efe642451abe709c223b6d435977b0ba3134e0483ad2f057",
    ),
    "wide": (
        "glimmer-wide.gguf",
        "00fc9bcaf0e3a2e00a403d38455ef19ede05306ec96eb211b7150d2b4ef8b13a",
    ),
}
MODEL = "glimmer"
FLAGS = [
    "--offline",
    "--no-webui",
    "--no-cache-prompt",
    "--cache-ram",
    "0",
    "--parallel",
    "1",
    "--threads-http",
    "2",
    "--no-repack",
    "--lazy-mode",
    "auto",
    "--fit",
    "off",
    "-ngl",
    "0",
    "--no-mmproj-offload",
    "-c",
    "4096",
    "-fa",
    "on",
    "-ub",
    "128",
    "-b",
    "512",
    "-t",
    "4",
    "-tb",
    "4",
    "--reasoning-effort",
    "low",
    "--reasoning-budget",
    "0",
    "--reasoning-format",
    "deepseek",
    "-ctk",
    "f16",
    "-ctv",
    "f16",
]


def query(sock, row):
    encoded = base64.b64encode(row["image"]["bytes"]).decode("ascii")
    content = [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}},
        {"type": "text", "text": row["query"] + qa.SUFFIX},
    ]
    reply = qa.request(
        sock,
        "/v1/chat/completions",
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0.0,
            "max_tokens": 64,
            "seed": 44,
            "cache_prompt": False,
        },
    )
    (choice,) = reply["choices"]
    reason = choice["finish_reason"]
    answer = choice["message"].get("content")
    if answer is None and reason == "length":
        answer = ""
    if not isinstance(answer, str) or reason not in ("stop", "length"):
        raise ValueError("Malformed completion")
    answer = answer.strip().lower()
    exact, relaxed = qa.correct(answer, row["label"][0])
    return {
        "answer": answer,
        "empty": not answer,
        "exact": exact,
        "relaxed": relaxed,
        "prompt_tokens": reply["usage"]["prompt_tokens"],
        "completion_tokens": reply["usage"]["completion_tokens"],
        "length_limit": reason == "length",
    }


@contextmanager
def serve(args, variant, folder):
    name, expected = PROJECTORS[variant]
    projector = args.files / name
    if qa.digest(projector) != expected:
        raise ValueError(f"Different weights for {variant}")
    with (
        tempfile.TemporaryDirectory() as tmp,
        (folder / f"{variant}.log").open("ab") as log,
    ):
        sock = Path(tmp) / "server.sock"
        cmd = [
            args.server,
            "-m",
            args.files / TEXT,
            "--mmproj",
            projector,
            "--alias",
            MODEL,
            "--host",
            sock,
            "--image-max-tokens",
            str(args.cap),
            *FLAGS,
        ]
        server = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
        try:
            end = time.monotonic() + 480
            while time.monotonic() < end:
                if server.poll() is not None:
                    raise RuntimeError(f"llama-server exited {server.returncode}")
                try:
                    if qa.request(sock, "/health"):
                        break
                except (FileNotFoundError, ConnectionRefusedError):
                    pass
                time.sleep(2)
            else:
                raise TimeoutError("llama-server failed to start")
            yield sock, server.pid
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


def peak_kib(pid):
    # This includes the mapped text weights, projector, cache and server overhead.
    status = Path(f"/proc/{pid}/status").read_text().splitlines()
    return int(next(line.split()[1] for line in status if line.startswith("VmHWM:")))


def run(args, variant, cases, signature):
    folder = args.private
    records = {}
    pending = []
    for i, example in cases:
        checkpoint = folder / f"{variant}-{i}.json"
        identity = {
            "row": i,
            "group": ("human", "machine")[example["human_or_machine"]],
            "image_sha256": hashlib.sha256(example["image"]["bytes"]).hexdigest(),
            "variant": variant,
            "cap": args.cap,
            "signature": signature,
        }
        if not checkpoint.exists():
            pending.append((checkpoint, identity, example))
            continue
        saved = json.loads(checkpoint.read_text())
        if any(saved[k] != v for k, v in identity.items()):
            raise ValueError("Checkpoint does not match these settings")
        records[i] = saved
    if pending:
        with serve(args, variant, folder) as (sock, pid):
            for checkpoint, identity, example in pending:
                start = time.monotonic()
                result = query(sock, example)
                elapsed = round(time.monotonic() - start, 3)
                record = {
                    **identity,
                    **result,
                    "seconds": elapsed,
                    "server_peak_kib": peak_kib(pid),
                }
                scratch = checkpoint.with_suffix(".partial")
                scratch.write_text(json.dumps(record))
                scratch.replace(checkpoint)
                records[identity["row"]] = record
                print(variant, len(records), "of", len(cases), elapsed, "s", flush=True)
    return records


def report(rows, out, order):
    records = []
    for i in order:
        original = rows["int4"][i]
        for key in rows:
            row = rows[key][i]
            identity = (
                "row",
                "group",
                "image_sha256",
                "signature",
                "cap",
                "prompt_tokens",
            )
            if any(row[t] != original[t] for t in identity):
                raise ValueError("Unpaired conditions")
            record = {k: v for k, v in row.items() if k not in ("answer", "signature")}
            record["matches_int4"] = row["answer"] == original["answer"]
            if "bf16" in rows:
                record["matches_bf16"] = row["answer"] == rows["bf16"][i]["answer"]
            records.append(record)
    if len(records) != len(rows) * len(order):
        raise ValueError("Missing comparisons")
    scratch = out.with_suffix(".partial")
    with scratch.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(records[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(records)
    scratch.replace(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--files", type=Path, required=True)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--cap", type=int, choices=[256, 512, 1024], default=256)
    parser.add_argument("--pairs", type=int, default=50)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument(
        "--variants", nargs="+", choices=list(PROJECTORS), default=list(PROJECTORS)
    )
    args = parser.parse_args()
    os.umask(0o077)
    args.files = args.files.resolve()
    args.server = args.server.resolve()
    args.private.mkdir(mode=0o700, parents=True, exist_ok=True)
    if args.private.stat().st_mode & 0o077 or args.private.is_symlink():
        raise ValueError("Use a private working directory")
    if (
        not 1 <= args.pairs <= 50
        or "int4" not in args.variants
        or len(set(args.variants)) != len(args.variants)
    ):
        raise ValueError("Select 1–50 pairs and include the INT4 reference once")
    if qa.digest(args.files / TEXT) != TEXT_SHA:
        raise ValueError("Unexpected text weights")
    cases = qa.sample(args.files / "chartqa.parquet", 51 if args.pilot else args.pairs)
    if args.pilot:
        cases = cases[-2:]
    sig = [
        qa.digest(args.server),
        qa.digest(Path(__file__)),
        qa.digest(Path(qa.__file__)),
        str(args.cap),
        str(args.pilot),
        TEXT_SHA,
        qa.TEST_SHA,
    ]
    records = {key: run(args, key, cases, sig) for key in args.variants}
    if args.pilot:
        for key, values in records.items():
            batch = list(values.values())
            print(
                key,
                "pilot",
                json.dumps(
                    {
                        "seconds": [v["seconds"] for v in batch],
                        "prompt_tokens": [v["prompt_tokens"] for v in batch],
                        "completion_tokens": [v["completion_tokens"] for v in batch],
                        "empty": sum(v["empty"] for v in batch),
                        "length_limits": sum(v["length_limit"] for v in batch),
                        "peak_kib": max(v["server_peak_kib"] for v in batch),
                    }
                ),
            )
        return
    report(records, args.private / "chartqa.csv", [i for i, _ in cases])


if __name__ == "__main__":
    main()
