"""Eight short, greedy checks of Neutrino-2 Q5_0 on stock Linux llama-server.

Use a trusted local server and weights. Requests use a private Unix socket.
Powered by Neutrino, Fermion Research.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import resource
import shutil
import signal
import socket
import subprocess as sp
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from prompts import CREDIT, EXAMPLES, fingerprint, messages

SERVER = [
    "--offline",
    "--no-webui",
    "--no-warmup",
    "--no-repack",
    "--load-mode",
    "mmap",
    "--fit",
    "off",
    "--device",
    "none",
    "-ngl",
    "0",
    "-np",
    "1",
    "-c",
    "2048",
    "-b",
    "512",
    "-ub",
    "128",
    "-t",
    "2",
    "-tb",
    "2",
    "--poll",
    "0",
    "--poll-batch",
    "0",
    "-fa",
    "on",
    "-ctk",
    "f16",
    "-ctv",
    "f16",
    "--reasoning",
    "off",
    "--cache-ram",
    "0",
]
HEADER = "806171aabf08166a2ae5381b6682a63d1fc94da0aafdb22113eab878f8b0eec6"


def require(ok, message):
    if not ok:
        raise ValueError(message)


class UnixHTTP(http.client.HTTPConnection):
    def __init__(self, path):
        super().__init__("localhost", timeout=2400)
        self.path = str(path)

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


def request(sock, route, payload=None):
    client = UnixHTTP(sock)
    try:
        if payload is None:
            client.request("GET", route)
        else:
            client.request(
                "POST", route, json.dumps(payload), {"Content-Type": "application/json"}
            )
        response = client.getresponse()
        require(response.status == 200, f"{route} returned HTTP {response.status}")
        raw = response.read(2**20)
        require(len(raw) < 2**20, "oversize response")
        if payload and payload.get("stream"):
            return parse_stream(raw)
        return json.loads(raw)
    finally:
        client.close()


def parse_stream(raw):
    chunks = [
        line[5:].strip() for line in raw.splitlines() if line.startswith(b"data:")
    ]
    require(chunks and chunks[-1] == b"[DONE]", "incomplete event stream")
    finish, pieces, usage = None, [], None
    for part in chunks[:-1]:
        event = json.loads(part)
        require("error" not in event, "stream error")
        if event.get("usage"):
            usage = event["usage"]
        for choice in event.get("choices", []):
            require(choice["index"] == 0, "unexpected choice")
            pieces.append(choice["delta"].get("content") or "")
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
    return {
        "choices": [{"message": {"content": "".join(pieces)}, "finish_reason": finish}],
        "usage": usage,
    }


@contextmanager
def serve(binary, model):
    with tempfile.TemporaryDirectory(prefix="n2-") as tmp:
        endpoint = Path(tmp) / "s.sock"
        require(len(bytes(endpoint)) < 104, "Set a shorter TMPDIR")
        cmd = [
            binary,
            "--host",
            str(endpoint),
            "-m",
            str(model),
            "--alias",
            "local-gguf",
            *SERVER,
        ]
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("LLAMA_", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"))
        }
        env.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        proc = sp.Popen(
            cmd,
            cwd=tmp,
            env=env,
            stdin=sp.DEVNULL,
            stdout=sp.PIPE,
            stderr=sp.STDOUT,
            start_new_session=True,
        )
        ready = threading.Event()
        found = set()

        def drain():
            # Wait for the process's own readiness message. Do not retain prompts or logs.
            try:
                for line in proc.stdout:
                    if b"listening on" in line and b".sock" in line:
                        found.add("ready")
                        ready.set()
                    for text in (
                        b"unknown argument",
                        b"failed to load",
                        b"invalid argument",
                        b"failed to allocate",
                        b"failed to create",
                        b"template error",
                    ):
                        if text in line.lower():
                            found.add(text.decode())
            finally:
                ready.set()

        reader = threading.Thread(target=drain, daemon=True)
        reader.start()
        try:
            require(ready.wait(800), "startup timeout")
            require(
                "ready" in found and endpoint.is_socket(),
                f"server startup failed: {sorted(found)}",
            )
            require(request(endpoint, "/health").get("status") == "ok", "health check")
            yield endpoint
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=45)
            except sp.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=15)
                raise
            reader.join(10)
            proc.stdout.close()
        require(proc.returncode == 0, "server exit status")


def check_inputs(sock):
    ref = json.loads(Path(__file__).with_name("references.json").read_bytes())["cases"]
    for key, turns, _ in EXAMPLES:
        text = request(sock, "/apply-template", {"messages": messages(turns)})["prompt"]
        ids = request(
            sock,
            "/tokenize",
            {"content": text, "add_special": False, "parse_special": True},
        )["tokens"]
        observed = fingerprint(text, ids)
        require(observed == ref[key], f"{key} input differs: {observed}")
    return ref


def complete(sock, key, turns, expected, prompt):
    is_stream = key == "stream"
    body = {
        "messages": messages(turns),
        "model": "local-gguf",
        "temperature": 0,
        "seed": 42,
        "max_tokens": 12,
        "stream": is_stream,
    }
    if is_stream:
        body["stream_options"] = {"include_usage": True}
    started = time.monotonic()
    answer = request(sock, "/v1/chat/completions", body)
    elapsed = round(time.monotonic() - started, 3)
    (choice,) = answer["choices"]
    text = (choice["message"].get("content") or "").strip()
    usage = answer.get("usage")
    require(
        usage and usage["prompt_tokens"] == prompt["tokens"], f"{key} input token count"
    )
    require(0 < usage["completion_tokens"] <= 12, "invalid usage")
    return {
        "case": key,
        "stream": is_stream,
        "prompt_tokens": usage["prompt_tokens"],
        "output_tokens": usage["completion_tokens"],
        "finish": choice["finish_reason"],
        "nonempty": bool(text),
        "seconds": elapsed,
        "exact": text == expected,
        "trimmed_answer_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


def run(binary, model, report):
    require(model.stat().st_size == 18_648_080_320, "Check GGUF size")
    with model.open("rb") as f:
        require(
            hashlib.sha256(f.read(11_999_872)).hexdigest() == HEADER,
            "Check GGUF header",
        )
    require(not report.exists(), "Choose a new report")
    print(CREDIT, flush=True)
    records = []
    start = time.monotonic()
    with serve(binary, model) as sock:
        startup = round(time.monotonic() - start, 3)
        print("Server ready", startup, "seconds", flush=True)
        reference = check_inputs(sock)
        print("All rendered prompts and token IDs match", flush=True)
        for key, turns, expected in EXAMPLES:
            result = complete(sock, key, turns, expected, reference[key])
            records.append(result)
            print(
                key,
                result["finish"],
                "exact",
                result["exact"],
                result["seconds"],
                "seconds",
                flush=True,
            )
    report_data = {
        "credit": CREDIT,
        "model": "Neutrino-2 Q5_0 by paulccg, based on Fermion Research's Neutrino-2",
        "header_sha256": HEADER,
        "flags": SERVER,
        "template_and_ids_match": True,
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
        json.dump(report_data, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("report", type=Path)
    cli.add_argument("--binary", default="llama-server")
    args = cli.parse_args()
    binary = shutil.which(args.binary)
    if not binary:
        cli.error("Use --binary with a trusted llama-server path.")
    run(Path(binary).resolve(), args.model.resolve(), args.report)
