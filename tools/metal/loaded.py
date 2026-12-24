"""Load the pinned SmolLM2 file in llama-server and compare its final buffers with the Apple M3 table."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import http.client
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from which_gguf_device import parse_report  # noqa: E402

MODEL = "unsloth/SmolLM2-135M-Instruct-GGUF:Q4_K_M"
DIGEST = "ed5fa30c487b282ec156c29062f1222e5c20875a944ac98289dbd242e947f747"
CASES = [(k, n) for k in ("f16", "q8_0", "q4_0") for n in (2048, 4096, 8192)]
PROMPT = "The capital of France is"
REQUEST = {"prompt": PROMPT, "n_predict": 8, "temperature": 0.0, "seed": 42, "ignore_eos": True}


def check_model(path):
    if path.stat().st_size != 105454144:
        raise ValueError("Check file length")
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    if sha.hexdigest() != DIGEST:
        raise ValueError("Check file digest")


class UnixHTTP(http.client.HTTPConnection):
    """Use a private Unix socket. The server never needs a TCP port."""

    def __init__(self, path):
        super().__init__("localhost", timeout=30)
        self.path = str(path)

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


def request(path, post=False):
    conn = UnixHTTP(path)
    try:
        if post:
            conn.request("POST", "/completion", json.dumps(REQUEST), {"Content-Type": "application/json"})
        else:
            conn.request("GET", "/health")
        response = conn.getresponse()
        return response.status, json.loads(response.read(256 * 1024))
    finally:
        conn.close()


def complete(proc, endpoint):
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited during startup ({proc.returncode})")
        try:
            status, health = request(endpoint)
        except (FileNotFoundError, ConnectionRefusedError):
            status = 503
        if status == 200 and health.get("status") == "ok":
            break
        if status != 503:
            raise RuntimeError(f"Unexpected health status ({status})")
        time.sleep(0.15)
    else:
        raise TimeoutError("llama-server startup")
    status, reply = request(endpoint, True)
    if status != 200 or reply.get("truncated") or reply.get("stop_type") != "limit":
        raise RuntimeError("Completion did not reach the eight-token limit")
    tokens = reply["timings"]["predicted_n"]
    if tokens != REQUEST["n_predict"] or not reply["content"].strip():
        raise ValueError("Check generated token count and content")
    return {"prompt_tokens": reply["tokens_evaluated"], "generated_tokens": tokens}


def load(binary, model, kv, ctx):
    if (kv, ctx) not in CASES:
        raise ValueError("Choose one of the nine reference cases")
    env = {"PATH": os.defpath, "LANG": "en_US.UTF-8", "HF_HUB_OFFLINE": "1"}
    with tempfile.TemporaryDirectory(prefix="llm-", dir="/private/tmp") as tmp:
        endpoint = Path(tmp) / "a.sock"
        cmd = [
            binary, "--host", str(endpoint), "--no-webui", "--offline", "--no-mmproj",
            "--fit", "off", "-np", "1", "-ngl", "all", "-dev", "MTL0", "-fa", "on", "-t", "2",
            "-b", "512", "-ub", "128", "-ctk", kv, "-ctv", kv, "-c", str(ctx),
            "--log-jsonl", "-m", str(model),
        ]
        env.update(TMPDIR=tmp, HOME=tmp)
        with tempfile.TemporaryFile(dir=tmp) as stream:
            proc = subprocess.Popen(cmd, cwd=tmp, env=env, stdin=subprocess.DEVNULL,
                                    stdout=stream, stderr=subprocess.DEVNULL)
            try:
                counts = complete(proc, endpoint)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                        raise
            if proc.returncode:
                raise RuntimeError(f"llama-server exited with {proc.returncode}")
            stream.seek(0)
            rows = parse_report(stream.read(4 * 1024**2))
    if [(r["kind"], r["name"]) for r in rows] != [("device", "MTL0"), ("host", "Host")]:
        raise ValueError("Expected one Metal device and a Host row")
    mib = [r[k] for r in rows for k in ("model", "context", "compute", "self")]
    return {"kv": kv, "context": ctx, **counts, "loaded_mib": mib}


def compare(index, sample):
    build, i = index["builds"][MODEL]
    plan = index["profiles"][i][sample["kv"]][str(sample["context"])][:8]
    return {**sample, "planned_mib": plan, "reference_build": build, "match": sample["loaded_mib"] == plan}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="Local SmolLM2-135M-Instruct-Q4_K_M.gguf")
    parser.add_argument("--binary", default="llama-server")
    args = parser.parse_args()
    binary = shutil.which(args.binary)
    if sys.platform != "darwin" or not binary:
        parser.error("Use an Apple silicon Mac with llama-server on the PATH or specify --binary")
    file = args.file.resolve()
    check_model(file)
    index = json.loads(gzip.decompress((ROOT / "docs/apple-metal.json.gz").read_bytes()))
    for kv, ctx in CASES:
        sample = load(Path(binary).resolve(), file, kv, ctx)
        print(json.dumps(compare(index, sample)), flush=True)


if __name__ == "__main__":
    main()
