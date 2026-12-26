"""Reproduce the CPU slot checks with llama-server b13638 and one of three local GGUFs."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import http.client
import json
import os
import re
import shutil
import signal
import socket
import subprocess as sp
import sys
import tempfile
import threading
from pathlib import Path

BUILD = "cbe12fcef"
FILES = {
    "ed5fa30c487b282ec156c29062f1222e5c20875a944ac98289dbd242e947f747": "SmolLM2 135M",
    "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db": "Qwen2.5 0.5B",
    "bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517": "Qwen3.5 0.8B",
}
# Context, parallel slots, unified flag, per-slot limit. None means omitted.
CASES = {
    "auto": (8192, None, None, None),
    "explicit": (8192, 4, None, None),
    "shared": (8192, 4, True, None),
    "single": (8192, 1, None, None),
    "two": (8192, 2, False, None),
    "three": (8192, 3, False, None),
    "odd": (8193, 4, False, None),
    "auto-false": (8192, None, False, None),
    "auto-cap": (None, None, None, 1536),
    "split-cap": (None, 4, None, 1536),
    "cap": (8192, 4, True, 3072),
    "lower-cap": (8192, 4, False, 1536),
    "higher-cap": (8192, 4, False, 3072),
    "shared-odd": (8001, 3, True, 2500),
}
SMALL = {
    "model": (0, 4, True, 3072),
    "omitted": (None, 4, True, 3072),
    "training": (12288, 1, False, None),
    "split-short": (1024, 4, False, None),
    "shared-short": (1024, 4, True, 300),
    "auto-short": (512, None, None, None),
}


def require(ok, reason="Unexpected server output. Use llama.cpp b13638."):
    if not ok:
        raise ValueError(reason)


def flags(case):
    ctx, parallel, unified, limit = case
    out = []
    if ctx is not None:
        out.extend(("-c", str(ctx)))
    if parallel is not None:
        out.extend(("-np", str(parallel)))
    if unified is not None:
        out.append("--kv-unified" if unified else "--no-kv-unified")
    if limit is not None:
        out.extend(("--kv-unified-per-slot", str(limit)))
    return out


class Unix(http.client.HTTPConnection):
    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.host)


def get(sock, name, body=None):
    con = Unix(str(sock), timeout=240)
    try:
        con.request(
            "GET" if body is None else "POST",
            name,
            body=json.dumps(body).encode() if body is not None else None,
            headers={"Host": "localhost", "Content-Type": "application/json"},
        )
        resp = con.getresponse()
        data = resp.read(2097153)
        require(len(data) < 2097153)
        return resp.status, json.loads(data)
    finally:
        con.close()


def interrupt(signum, frame):
    raise KeyboardInterrupt


@contextlib.contextmanager
def serve(server, path, args, threads=1):
    with tempfile.TemporaryDirectory(prefix="slottest-", dir="/tmp") as tmp:
        sock = Path(tmp) / "task.sock"
        flags = [
            "--offline",
            "--host",
            str(sock),
            "--alias",
            "slots",
            "--no-webui",
            "--no-warmup",
            "-m",
            str(path),
            "-t",
            str(threads),
            "-tb",
            str(threads),
            "-b",
            "512",
            "-ub",
            "128",
            "--cache-ram",
            "0",
            "--fit",
            "off",
            "--device",
            "none",
            "--no-repack",
            "-ngl",
            "0",
            "--no-context-shift",
            "-fa",
            "on",
            "--reasoning",
            "off",
            "--verbosity",
            "4",
            "--slots",
            "-ctk",
            "f16",
            "-ctv",
            "f16",
            *args,
        ]
        env = {
            "HOME": tmp,
            "PATH": os.getenv("PATH", "/usr/bin:/bin"),
            "OMP_NUM_THREADS": str(threads),
            "HF_HUB_OFFLINE": "1",
            "LC_ALL": "C.UTF-8",
        }
        if "LD_LIBRARY_PATH" in os.environ:
            env["LD_LIBRARY_PATH"] = os.environ["LD_LIBRARY_PATH"]
        p = sp.Popen(
            [server, *flags],
            stdin=sp.DEVNULL,
            stderr=sp.STDOUT,
            stdout=sp.PIPE,
            cwd=tmp,
            env=env,
            start_new_session=True,
        )
        ready = threading.Event()
        lines = []

        def capture():
            try:
                for row in p.stdout:
                    if len(lines) < 20000:
                        lines.append(row[:4096].decode("utf-8", "replace").rstrip())
                    if b"listening on unix://" in row:
                        ready.set()
            finally:
                ready.set()

        reader = threading.Thread(target=capture, daemon=True)
        reader.start()
        try:
            if not (ready.wait(110) and p.poll() is None and sock.is_socket()):
                raise ValueError(
                    "Could not start llama-server. Check free memory and the build."
                )
            require(get(sock, "/health") == (200, {"status": "ok"}))
            yield sock, lines
        finally:
            if p.poll() is None:
                p.terminate()
            try:
                p.wait(35)
            except sp.TimeoutExpired:
                p.kill()
                p.wait(9)
            reader.join(7)
            p.stdout.close()
        require(p.returncode == 0 and not reader.is_alive() and len(lines) < 20000)


def measure(log):
    def one(pattern):
        found = re.findall(pattern, log)
        require(len(found) == 1, "Missing or ambiguous startup field " + pattern[:35])
        return found[0]

    require(f"common_params_print_info: build 13638 ({BUILD})" in log)
    require("setting address family to AF_UNIX" in log and "offloaded 0/" in log)
    fields = {}
    for key in ("n_ctx", "n_ctx_seq", "n_seq_max", "n_batch", "n_ubatch"):
        fields[key] = int(one(r"llama_context: " + key + r"\s*=\s*(\d+)"))
    require(fields["n_batch"] == 512 and fields["n_ubatch"] == 128)
    require(one(r"llama_context: flash_attn\s*=\s*(\w+)") == "enabled")
    unified = one(r"llama_context: kv_unified\s*=\s*(true|false)")
    count, slot, final = one(
        r"initializing, n_slots = (\d+), n_ctx_slot = (\d+), kv_unified = '(true|false)'"
    )
    require(int(count) == fields["n_seq_max"] and final == unified)
    total, cells, layers, streams, k, v = one(
        r"llama_kv_cache: size =\s*([\d.]+) MiB \(\s*(\d+) cells,\s*(\d+) layers,"
        r"\s*\d+/(\d+) seqs\), K \(f16\):\s*([\d.]+) MiB, V \(f16\):\s*([\d.]+) MiB"
    )
    require(abs(float(total) - float(k) - float(v)) < 0.016)
    require(int(cells) * int(streams) == fields["n_ctx"])
    require(int(streams) == (1 if unified == "true" else int(count)))
    state = re.findall(r"llama_memory_recurrent: size =\s*([\d.]+) MiB", log)
    require(len(state) == log.count("llama_memory_recurrent: size =") <= 1)
    return {
        "pool": fields["n_ctx"],
        "sequence": fields["n_ctx_seq"],
        "train": int(one(r"print_info: n_ctx_train\s*=\s*(\d+)")),
        "slots": int(count),
        "slot": int(slot),
        "unified": unified == "true",
        "cells": int(cells),
        "layers": int(layers),
        "streams": int(streams),
        "kv_mib": float(total),
        "state_mib": sum(map(float, state)),
    }


def request(sock, path):
    status, data = get(sock, path)
    require(status == 200)
    return data


def boundaries(sock, n):
    status, tokenized = get(
        sock, "/tokenize", {"content": " rain", "add_special": False}
    )
    require(status == 200)
    token = tokenized["tokens"][0]
    rows = []
    for length, ceiling in ((n, 1), (n - 1, 2), (n - 4, 4), (n - 4, 3)):
        status, result = get(
            sock,
            "/completion",
            {
                "prompt": [token] * length,
                "n_predict": ceiling,
                "temperature": 0,
                "ignore_eos": True,
                "cache_prompt": False,
            },
        )
        require(status == (400 if length == n else 200))
        row = {"input": length, "request": ceiling, "status": status}
        if status == 200:
            require(result["tokens_evaluated"] == length)
            row.update(
                output=result["tokens_predicted"],
                truncated=result["truncated"],
                stop=result["stop_type"],
            )
        else:
            error = result["error"]
            require(error["n_prompt_tokens"] == length and error["n_ctx"] == n)
            require(error["type"] == "exceed_context_size_error")
            row.update(error=error["type"])
        rows.append(row)
    return rows


def probe(server, model, label, case):
    options = flags(case)
    with serve(server, model, options) as (sock, lines):
        props = request(sock, "/props")
        (meta,) = request(sock, "/v1/models")["data"]
        info = meta["meta"]
        slots = request(sock, "/slots")
        count = props["total_slots"]
        n = props["default_generation_settings"]["n_ctx"]
        require(
            count == len(slots) and sorted(x["id"] for x in slots) == list(range(count))
        )
        require(n == info["n_ctx"] and all(x["n_ctx"] == n for x in slots))
        results = boundaries(sock, n) if label.endswith("-short") else []
    actual = measure("\n".join(lines))
    require(
        actual["slot"] == n
        and actual["slots"] == count
        and actual["train"] == info["n_ctx_train"]
    )
    return dict(
        case=label,
        args=options,
        **actual,
        props=n,
        models=info["n_ctx"],
        slot_sizes=[x["n_ctx"] for x in slots],
        trials=results,
    )


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(args):
    require(
        sys.platform.startswith("linux") and sys.version_info >= (3, 11),
        "Use Linux with Python 3.11+.",
    )
    require(
        not os.path.lexists(args.save) and args.save.parent.is_dir(),
        "Choose a new report filename.",
    )
    require(args.model.is_file(), "Pass the path to one local GGUF.")
    model = args.model.resolve(strict=True)
    file_hash = checksum(model)
    require(file_hash in FILES, "Use a listed Q4_K_M file at its tested revision.")
    found = shutil.which(args.server)
    require(found, "Install llama-server b13638 on PATH or specify --server.")
    server = Path(found).resolve(strict=True)
    binary = checksum(server)
    cases = dict(CASES)
    if FILES[file_hash] == "SmolLM2 135M":
        cases.update(SMALL)
    rows = []
    for key, case in cases.items():
        print(f"Checking {key}", file=sys.stderr, flush=True)
        rows.append(probe(server, model, key, case))
    require(
        checksum(model) == file_hash and checksum(server) == binary, "Input changed."
    )
    return {
        "build": 13638,
        "commit": BUILD,
        "model_sha256": file_hash,
        "server_sha256": binary,
        "runs": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("model", type=Path)
    parser.add_argument("--server", default="llama-server")
    parser.add_argument("--save", required=True, type=Path)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, interrupt)
    try:
        report = run(args)
        with args.save.open("x", encoding="utf-8") as file:
            file.write(
                json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n"
            )
        print(len(report["runs"]), "server starts verified.")
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted. Discard any partial report.\n")
    except (OSError, http.client.HTTPException, sp.SubprocessError):
        parser.exit(2, "Check the paths, server build and free memory.\n")
    except (ValueError, KeyError, TypeError, IndexError, AttributeError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
