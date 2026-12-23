"""Paired ChartQA spot check using a local llama.cpp server and a private Unix socket."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import http.client
import json
import math
import os
import socket
import subprocess
import tempfile
import time
from pathlib import Path

TEST_SHA = "efcf31333368c485eb569ec7bd4cc3694bd0e8e1a06c503124b51d27c924491d"
TEXT = {
    "Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf": "8f74f0d5a9dda914c5dc2046249002d529cdbb84155559514921779d68b61810",
    "Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf": "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
}
PROJECTORS = {
    "bf16": "db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e",
    "standard": "a9a7a9f782a7865bf7df063814d0c7914d4c726979c397f9bcad7bd8a79cc491",
    "padded": "84d7ea5a31ad9db1295e4d0a3034d199c35f0c883f88948f96d4a127d2d1399c",
}
SUFFIX = "\nAnswer with the shortest possible word, phrase or number. Do not explain."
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
    "--reasoning",
    "off",
    "--image-max-tokens",
    "1024",
    "-ctk",
    "f16",
    "-ctv",
    "f16",
]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def number(text):
    try:
        n = float(text[:-1]) / 100 if text.endswith("%") else float(text)
        return n if math.isfinite(n) else None
    except ValueError:
        return None


def correct(prediction, label):
    prediction = prediction.strip().lower()
    label = label.strip().lower()
    left, right = number(prediction), number(label)
    matched = prediction == label
    relaxed = matched
    if left is not None and right:
        relaxed = abs(left - right) / abs(right) <= 0.05
    return matched, relaxed


def sample(path, pairs=50):
    import pyarrow.parquet as pq

    if digest(path) != TEST_SHA:
        raise ValueError("Unexpected ChartQA test file")
    groups = [[], []]
    table = pq.ParquetFile(path)
    for i, kind in enumerate(
        table.read(columns=["human_or_machine"]).column(0).to_pylist()
    ):
        key = hashlib.sha256(f"which-gguf-chartqa-v1/{i}".encode()).digest()
        groups[kind].append((key, i))
    if [len(g) for g in groups] != [1250, 1250] or not 1 <= pairs <= 1250:
        raise ValueError("Invalid sample")
    ordered = [
        i
        for pair in zip(*[sorted(g)[:pairs] for g in groups], strict=True)
        for _, i in pair
    ]
    wanted = set(ordered)
    selected = {}
    i = 0
    for part in table.iter_batches(batch_size=64, use_threads=False):
        for row in part.to_pylist():
            if i in wanted:
                assert len(row["label"]) == 1
                selected[i] = row
            i += 1
    return [(i, selected[i]) for i in ordered]


class Local(http.client.HTTPConnection):
    def __init__(self, path):
        super().__init__("localhost", timeout=600)
        self.path = str(path)

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


def request(sock, route, payload=None):
    client = Local(sock)
    try:
        body = json.dumps(payload).encode() if payload is not None else None
        client.request(
            "POST" if body else "GET", route, body, {"Content-Type": "application/json"}
        )
        response = client.getresponse()
        data = response.read()
        if response.status == 503 and route == "/health":
            return False
        if response.status != 200:
            raise RuntimeError(f"Local inference returned HTTP {response.status}")
        return json.loads(data)
    finally:
        client.close()


def query(sock, row):
    encoded = base64.b64encode(row["image"]["bytes"]).decode("ascii")
    content = [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}},
        {"type": "text", "text": row["query"] + SUFFIX},
    ]
    reply = request(
        sock,
        "/v1/chat/completions",
        {
            "model": "qwen4",
            "messages": [{"role": "user", "content": content}],
            "temperature": 0.0,
            "max_tokens": 64,
            "seed": 44,
            "cache_prompt": False,
        },
    )
    (choice,) = reply["choices"]
    answer = choice["message"]["content"]
    if not isinstance(answer, str) or choice["finish_reason"] not in ("stop", "length"):
        raise ValueError("Missing completion")
    exact, relaxed = correct(answer, row["label"][0])
    return {
        "answer": answer.strip().lower(),
        "exact": exact,
        "relaxed": relaxed,
        "prompt_tokens": reply["usage"]["prompt_tokens"],
        "completion_tokens": reply["usage"]["completion_tokens"],
        "length_limit": choice["finish_reason"] == "length",
    }


def run(args, variant, cases, folder, signature):
    results = []
    missing = []
    for i, row in cases:
        checkpoint = folder / f"{variant}-{i}.json"
        if checkpoint.is_file():
            record = json.loads(checkpoint.read_text())
            if (
                record["signature"] != signature
                or record["row"] != i
                or record["variant"] != variant
            ):
                raise ValueError("Scratch directory belongs to another run")
            results.append(record)
        else:
            missing.append((i, row, checkpoint))
    if not missing:
        return results
    with (
        tempfile.TemporaryDirectory() as tmp,
        (folder / f"{variant}.log").open("ab") as log,
    ):
        sock = Path(tmp) / "evaluation.sock"
        command = [
            args.server,
            "-m",
            args.files / next(iter(TEXT)),
            "--mmproj",
            args.files / (variant + ".gguf"),
            "--alias",
            "qwen4",
            "--host",
            sock,
            *FLAGS,
        ]
        server = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=log, stderr=log
        )
        try:
            end = time.monotonic() + 480
            while time.monotonic() < end:
                if server.poll() is not None:
                    raise RuntimeError(f"Server exited with code {server.returncode}")
                try:
                    if request(sock, "/health"):
                        break
                except (FileNotFoundError, ConnectionRefusedError):
                    pass
                time.sleep(2)
            else:
                raise TimeoutError("Server startup timed out")
            for i, row, checkpoint in missing:
                start = time.monotonic()
                record = {
                    "row": i,
                    "variant": variant,
                    "signature": signature,
                    "group": ("human", "machine")[row["human_or_machine"]],
                    "image_sha256": hashlib.sha256(row["image"]["bytes"]).hexdigest(),
                    **query(sock, row),
                }
                scratch = checkpoint.with_suffix(".tmp")
                scratch.write_text(json.dumps(record))
                scratch.replace(checkpoint)
                results.append(record)
                print(
                    variant,
                    len(results),
                    "of",
                    len(cases),
                    round(time.monotonic() - start, 1),
                    "s",
                    flush=True,
                )
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
    return results


def report(rows, out, order):
    index = {(r["row"], r["variant"]): r for r in rows}
    if len(index) != len(rows) or len(index) != len(PROJECTORS) * len(order):
        raise ValueError("Unpaired cases")
    records = []
    for i in order:
        original = index[i, "bf16"]
        for key in PROJECTORS:
            row = index[i, key]
            if any(
                row[t] != original[t]
                for t in ("image_sha256", "group", "prompt_tokens", "signature")
            ):
                raise ValueError("Input mismatch")
            records.append(
                {k: v for k, v in row.items() if k not in ("answer", "signature")}
                | {"matches_bf16": original["answer"] == row["answer"]}
            )
    with out.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(records[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(records)
    for name in PROJECTORS:
        sub = [r for r in records if r["variant"] == name]
        print(
            name,
            len(sub),
            "cases",
            {
                k: sum(row[k] for row in sub)
                for k in ("exact", "relaxed", "matches_bf16")
            },
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--files", type=Path, required=True, help="Local GGUF files and chartqa.parquet"
    )
    parser.add_argument(
        "--server", type=Path, required=True, help="llama-server b13638"
    )
    parser.add_argument(
        "--private", type=Path, required=True, help="Private working directory"
    )
    parser.add_argument(
        "--pairs",
        type=int,
        default=50,
        help="Number per group (published protocol uses 50)",
    )
    args = parser.parse_args()
    os.umask(0o077)
    args.server = args.server.resolve()
    folder = args.private
    folder.mkdir(exist_ok=True, parents=True, mode=0o700)
    if folder.stat().st_mode & 0o077:
        raise ValueError("Please use a private directory")
    for filename, sha in (
        TEXT | {k + ".gguf": v for k, v in PROJECTORS.items()}
    ).items():
        if digest(args.files / filename) != sha:
            raise ValueError(f"Wrong checksum for {filename}")
    cases = sample(args.files / "chartqa.parquet", args.pairs)
    signature = digest(args.server) + digest(Path(__file__))
    rows = []
    for key in PROJECTORS:
        rows.extend(run(args, key, cases, folder, signature))
    report(rows, folder / "chartqa.csv", [i for i, _ in cases])


if __name__ == "__main__":
    main()
