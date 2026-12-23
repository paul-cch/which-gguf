"""Run two short prompts in each of two cache formats on the complete Last Loop model."""

from __future__ import annotations

import argparse
import csv
import http.client
import json
import os
import signal
import socket
import subprocess
import tempfile
import time
from pathlib import Path

from common import FILE, digest, require

TESTS = [
    ("What is 17 + 25? Reply with just the number.", "42"),
    (
        "Red costs 9, blue costs 5 and green costs 7. Which is cheapest? Reply with just the color.",
        "blue",
    ),
]


class Connection(http.client.HTTPConnection):
    def __init__(self, address, timeout=1200):
        super().__init__("localhost", timeout=timeout)
        self.address = address

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(str(self.address))


def request(address, route, body=None):
    con = Connection(address)
    try:
        if body is not None:
            con.request(
                "POST", route, json.dumps(body), {"Content-Type": "application/json"}
            )
        else:
            con.request("GET", route)
        r = con.getresponse()
        if r.status == 503 and route == "/health":
            return None
        require(r.status == 200, "HTTP error " + str(r.status))
        if route == "/models/sse":
            event = r.readline(250000)
            require(
                event.startswith(b"data: ") and event.endswith(b"\n"),
                "Unexpected event",
            )
            return json.loads(event[6:])["data"]["memory"]
        return json.loads(r.read(250000))
    finally:
        con.close()


def save(path, doc):
    with path.open("x") as f:
        json.dump(doc, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def one(args, cache, model, expected):
    flags = [
        "--verbosity",
        "4",
        "--offline",
        "--no-repack",
        "--load-mode",
        "mmap",
        "--fit",
        "off",
        "--alias",
        "dory",
        "--no-webui",
        "--no-context-shift",
        "-ngl",
        "0",
        "-fa",
        "on",
        "-c",
        "4096",
        "-b",
        "512",
        "-ub",
        "512",
        "-t",
        "2",
        "-tb",
        "2",
        "--parallel",
        "1",
        "--cache-ram",
        "0",
        "-ctk",
        cache,
        "-ctv",
        cache,
        "--jinja",
        "--reasoning",
        "off",
    ]
    path = args.out / (cache + ".log")
    output = {"cache": cache, "flags": flags, "answers": []}
    with tempfile.TemporaryDirectory(prefix="dorycpu-") as tmp, path.open("xb") as log:
        sock = Path(tmp) / "cpu.sock"
        env = {
            "PATH": os.defpath,
            "HOME": tmp,
            "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "1",
            "LC_ALL": "C.UTF-8",
            "HF_HUB_OFFLINE": "1",
            "TERM": "dumb",
            "NO_COLOR": "1",
            "LD_LIBRARY_PATH": str(args.server.parent),
        }
        proc = subprocess.Popen(
            [args.server, "-m", model, "--host", sock, *flags],
            env=env,
            cwd=tmp,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stderr=log,
            stdout=log,
        )
        try:
            end = time.monotonic() + 900
            while time.monotonic() < end:
                require(proc.poll() is None, "Server stopped during startup")
                try:
                    if request(sock, "/health"):
                        break
                except (FileNotFoundError, ConnectionRefusedError):
                    pass
                time.sleep(2)
            else:
                raise TimeoutError("Server startup timed out")
            memory = request(sock, "/models/sse")
            (host,) = [
                device for device in memory["devices"] if device["kind"] == "host"
            ]
            observed = {k: host[k] for k in ("model", "context", "compute")}
            output["server_bytes"] = observed
            output["plan_bytes"] = expected
            save(args.out / (cache + "-allocations.json"), output)
            require(
                memory["n_ctx"] == 4096 and observed == expected, "Allocation mismatch"
            )
            print(cache, "allocated", observed, flush=True)
            for i, (prompt, target) in enumerate(TESTS):
                body = {
                    "model": "dory",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0,
                    "seed": 42,
                    "max_tokens": 12,
                    "cache_prompt": False,
                    "stream": False,
                }
                reply = request(sock, "/v1/chat/completions", body)
                item = reply["choices"][0]
                text = item["message"]["content"]
                usage = reply["usage"]
                require(
                    isinstance(text, str)
                    and usage["prompt_tokens"] > 0
                    and usage["completion_tokens"] > 0,
                    "Invalid completion",
                )
                answer = {
                    "request": body,
                    "target": target,
                    "reply": text,
                    "finish_reason": item["finish_reason"],
                    "match": text.strip().lower() == target,
                    "prompt_tokens": usage["prompt_tokens"],
                    "completion_tokens": usage["completion_tokens"],
                    "cached_tokens": usage.get("prompt_tokens_details", {}).get(
                        "cached_tokens"
                    ),
                }
                save(args.out / f"{cache}-reply-{i}.json", answer)
                output["answers"].append(answer)
                print(
                    cache,
                    "prompt",
                    i,
                    "exact",
                    answer["match"],
                    "stop",
                    answer["finish_reason"],
                    flush=True,
                )
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
        require(proc.returncode == 0, "Unclean shutdown")
    output["log_sha256"] = digest(path)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "server", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.server = args.server.resolve()
    model = (args.folder / FILE).resolve()
    audit = json.loads((args.folder / "audit.json").read_bytes())
    require(audit["sha256"] == digest(model), "Check model checksum")
    with (args.folder / "plans.csv").open() as f:
        rows = list(csv.DictReader(f))
    require(
        len(rows) == 192 and all(r["sha256"] == audit["sha256"] for r in rows),
        "Wrong plans",
    )
    os.umask(0o077)
    args.out.mkdir()
    info = {
        "model_sha256": audit["sha256"],
        "server_sha256": digest(args.server),
        "runtime": "shan18/llama.cpp c7a2009584dce855eb7dece379010e89f1ceb521",
        "platform": "Linux x86-64 CPU",
        "loops": 4,
        "mode": "last_loop",
        "override": False,
        "runs": [],
    }
    for cache in ("f16", "q8_0"):
        (row,) = [
            r
            for r in rows
            if (r["mode"], r["loops"], r["context_tokens"], r["cache"])
            == ("last_loop", "4", "4096", cache)
        ]
        expected = {k: int(row[k + "_bytes"]) for k in ("model", "context", "compute")}
        run = one(args, cache, model, expected)
        save(args.out / (cache + ".json"), run)
        info["runs"].append(run)
    save(args.out / "chat.json", info)


if __name__ == "__main__":
    main()
