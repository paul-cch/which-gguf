"""One local llama.cpp server and its non-streaming completion protocol."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

if Path(__file__).is_file() and not (Path(__file__).parent / "chartqa.py").exists():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision"))
from chartqa import digest, request

__all__ = ["complete", "digest", "require", "serve"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def peak(pid):
    fields = Path(f"/proc/{pid}/status").read_text().splitlines()
    return int(next(line.split()[1] for line in fields if line.startswith("VmHWM:")))


@contextmanager
def serve(server, model, context, kv, limit, draft=None, threads=4):
    """Use a private Unix socket so the check never opens a TCP port."""
    flags = [
        "--offline",
        "--no-webui",
        "--no-mmproj",
        "--no-warmup",
        "--no-context-shift",
        "--no-cache-prompt",
        "--cache-ram",
        "0",
        "--parallel",
        "1",
        "--threads-http",
        "1",
        "--no-repack",
        "--fit",
        "off",
        "-ngl",
        "0",
        "-ngld",
        "0",
        "-c",
        str(context),
        "-fa",
        "on",
        "-ub",
        "128",
        "-b",
        "512",
        "-ctk",
        kv,
        "-ctv",
        kv,
        "-ctkd",
        "f16",
        "-ctvd",
        "f16",
        "-t",
        str(threads),
        "-tb",
        str(threads),
        "-td",
        str(threads),
        "-tbd",
        str(threads),
        "--reasoning",
        "off",
        "--chat-template-kwargs",
        '{"enable_thinking":false}',
        "-lv",
        "4",
        "--log-colors",
        "off",
    ]
    if limit:
        flags.extend(["--spec-type", "draft-mtp", "--spec-draft-n-max", str(limit)])
    if draft:
        require(limit, "A separate draft needs a positive limit")
        flags.extend(["-md", str(draft)])
    with tempfile.TemporaryDirectory() as tmp:
        sock = Path(tmp) / "model.sock"
        log = Path(tmp) / "server.log"
        cmd = [server, "-m", model, "--host", sock, *flags]
        with log.open("xb") as out:
            proc = subprocess.Popen(
                cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=out
            )
            try:
                start = time.monotonic()
                while time.monotonic() - start < 240:
                    if proc.poll() is not None:
                        raise RuntimeError(
                            f"Server startup failed with exit code {proc.returncode}"
                        )
                    try:
                        if request(sock, "/health"):
                            break
                    except (FileNotFoundError, ConnectionRefusedError):
                        pass
                    time.sleep(0.5)
                else:
                    raise RuntimeError("Server startup timed out")
                yield sock, proc.pid, log
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()


def complete(sock, pid, prompt, limit):
    body = {"messages": [{"role": "user", "content": prompt}]}
    rendered = request(sock, "/apply-template", body)["prompt"]
    data = {
        "prompt": rendered,
        "n_predict": limit,
        "cache_prompt": False,
        "temperature": 0,
        "seed": 44,
        "return_tokens": True,
    }
    start = time.monotonic_ns()
    result = request(sock, "/completion", data)
    elapsed = time.monotonic_ns() - start
    timing = result["timings"]
    tokens = result["tokens"]
    require(
        timing["cache_n"] == 0 and 0 < len(tokens) == timing["predicted_n"] <= limit,
        "Bad token accounting",
    )
    stats = {
        "prompt_sha256": hashlib.sha256(rendered.encode()).hexdigest(),
        "prompt_n": timing["prompt_n"],
        "cache_n": timing["cache_n"],
        "generated": len(tokens),
        "draft": timing.get("draft_n", 0),
        "accepted": timing.get("draft_n_accepted", 0),
        "stop": result["stop_type"],
        "peak_kib": peak(pid),
        "tokens_sha256": hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
        "prompt_ms": timing["prompt_ms"],
        "decode_ms": timing["predicted_ms"],
        "request_ms": round(elapsed / 1e6, 3),
    }
    require(0 <= stats["accepted"] <= stats["draft"], "Bad acceptance count")
    return stats, result["content"].strip()
