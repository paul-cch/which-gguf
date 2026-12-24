"""Load a verified Puli checkpoint locally, or run llama-server on a private socket."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import socket
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from app import Finish

ORIGINAL = "Powered by Loyal Puli 30B by Loyal (https://loyal.ai). Which GGUF? CPU runner, with AVX2 packing and activation quantization."
MAPPED = "Based on Loyal Puli 30B by Loyal (https://loyal.ai). Which GGUF? repacked the weights for AVX2 and uses quantized activations."
GGUF = "Based on Loyal Puli 30B by Loyal (https://loyal.ai). Converted to mixed Q4_K_M GGUF by Which GGUF?"
GGUF_SHA = "4bcd1814593ed03f02246c11462d9ab690b297b81ec052760779e97e6ae05ea4"
# Creation of LoyalAI/Loyal-Puli-30B on the Hub, in Unix time.
CREATED = 1797980804
FINAL = " to=user<|message|>"


def check_tokens(ids):
    if (
        not ids
        or ids[0] != 200000
        or ids.count(200000) != 1
        or any(type(t) is not int or t < 0 for t in ids)
    ):
        raise RuntimeError("Unexpected tokenization")
    return ids


def prompt_suffix(raw):
    if not raw.endswith("<|start|>assistant"):
        raise RuntimeError("The chat template did not open an assistant turn")
    return raw + FINAL


class Native:
    context = 8192
    created = CREATED

    def __init__(self, args):
        from puli_cpu import CREDIT, MAPPED_CREDIT
        from puli_cpu.cli import Prompts
        from puli_cpu.files import check_files, check_host, default_folder, download
        from puli_cpu.model import Model, Prefix

        check_host()
        self.layout = "mapped" if args.mapped else "original"
        self.credit = MAPPED_CREDIT if args.mapped else CREDIT
        if self.credit != (MAPPED if args.mapped else ORIGINAL):
            raise RuntimeError("Unexpected runner version. Use the documented wheel.")
        directory = args.model_dir or default_folder(args.mapped)
        if args.download:
            download(directory, mapped=args.mapped)
        check_files(directory, mapped=args.mapped)
        self.prompts = Prompts(directory, None)
        self.model = Model(directory, args.threads, False, mapped=args.mapped)
        self.prefix = Prefix(self.model, self.prompts.prefix())

    def prepare(self, messages):
        raw = self.prompts.template.render(
            messages=messages,
            bos_token="<|begin_of_text|>",
            add_generation_prompt=True,
            reasoning_strength="low",
            tools=None,
        )
        return check_tokens(
            self.prompts.tok.encode(prompt_suffix(raw), add_special_tokens=False).ids
        )

    def generate(self, ids, req):
        from puli_cpu.cli import visible
        from puli_cpu.model import STOP, generate

        # Restore only the public, fixed prefix. A custom system message
        # usually has a different prefix and always gets its own fresh state.
        prefix = self.prefix if req.messages[0]["role"] == "user" else None
        tokens = []
        emitted = ""
        reason = "length"
        for new in generate(
            self.model, ids, req.limit, req.temperature, req.seed, prefix
        ):
            tokens.append(new)
            if new in STOP:
                reason = "stop"
                break
            value = visible(
                self.prompts.tok.decode(tokens, skip_special_tokens=False), False
            )
            # A token may end mid-character or at the start of a control
            # marker. Keep only the ambiguous suffix until another arrives.
            pending = value.rstrip("\ufffd<")
            if not pending.startswith(emitted):
                raise RuntimeError("Tokenizer rewrote an already emitted prefix")
            if pending != emitted:
                yield pending[len(emitted) :]
                emitted = pending
        # A literal less-than at the end of the answer is valid. Incomplete
        # UTF-8 bytes from hitting the output limit are not useful text.
        if tokens:
            body = tokens[:-1] if reason == "stop" else tokens
            final = visible(
                self.prompts.tok.decode(body, skip_special_tokens=False), False
            ).rstrip("\ufffd")
            if not final.startswith(emitted):
                raise RuntimeError("Tokenizer rewrote an already emitted prefix")
            if final != emitted:
                yield final[len(emitted) :]
        yield Finish(len(tokens), reason)


class LocalConnection(http.client.HTTPConnection):
    def __init__(self, path, timeout):
        super().__init__("localhost", timeout=timeout)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(str(self.path))


class Llama:
    context = 2048
    created = CREATED
    layout = "gguf"
    credit = GGUF

    def __init__(self, path):
        self.socket = path

    @contextmanager
    def request(self, endpoint, payload=None, timeout=1800):
        c = LocalConnection(self.socket, timeout)
        try:
            body = None if payload is None else json.dumps(payload).encode()
            c.request(
                "GET" if body is None else "POST",
                endpoint,
                body,
                {"Content-Type": "application/json"},
            )
            with c.getresponse() as r:
                if r.status != 200:
                    raise RuntimeError(f"Local llama-server returned HTTP {r.status}")
                yield r
        finally:
            c.close()

    def prepare(self, messages):
        with self.request("/apply-template", {"messages": messages}) as r:
            raw = json.load(r)["prompt"]
        with self.request(
            "/tokenize",
            {
                "content": prompt_suffix(raw.removeprefix("<|begin_of_text|>")),
                # b13638 strips the template's BOS when the vocabulary
                # supplies it. Ask the tokenizer to add exactly one.
                "add_special": True,
                "parse_special": True,
            },
        ) as r:
            return check_tokens(json.load(r)["tokens"])

    def generate(self, ids, req):
        payload = {
            "prompt": ids,
            "stream": True,
            "n_predict": req.limit,
            "temperature": req.temperature,
            "top_p": 1.0,
            "top_k": 0,
            "min_p": 0,
            "repeat_penalty": 1.0,
            "cache_prompt": False,
            "stop": ["<|"],
        }
        if req.seed is not None:
            payload["seed"] = req.seed
        with self.request("/completion", payload) as r:
            for line in r:
                if not line.startswith(b"data: "):
                    continue
                part = json.loads(line[6:])
                if part.get("content"):
                    yield part["content"]
                if part["stop"]:
                    if (
                        part.get("truncated")
                        or part.get("model") != self.credit
                        or part["stop_type"] not in ("eos", "limit", "word")
                        or part["tokens_evaluated"] != len(ids)
                    ):
                        raise RuntimeError("Unexpected llama-server response")
                    reason = "length" if part["stop_type"] == "limit" else "stop"
                    yield Finish(part["tokens_predicted"], reason)
                    return
            raise RuntimeError("Incomplete llama-server stream")


def verify_gguf(path):
    if path.stat().st_size == 19246215936:
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() == GGUF_SHA:
                return
    raise ValueError(
        "Use the complete Loyal-Puli-30B-Q4_K_M.gguf from paulccg/Loyal-Puli-30B-GGUF."
    )


@contextmanager
def llama_server(binary, model, threads):
    # The private server has no UI, tool access or public listener. Its
    # completion metadata also carries the model credit in the alias.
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
        "2",
        "--no-repack",
        "--fit",
        "off",
        "-ngl",
        "0",
        "-c",
        str(Llama.context),
        "-fa",
        "on",
        "-b",
        "512",
        "-ub",
        "128",
        "-t",
        str(threads),
        "-tb",
        str(threads),
        "--jinja",
        "--chat-template-kwargs",
        '{"reasoning_strength":"low"}',
        "--alias",
        GGUF,
        "--log-disable",
    ]
    with tempfile.TemporaryDirectory(prefix="puli-", dir="/tmp") as tmp:
        path = Path(tmp) / "model.sock"
        env = {
            k: os.environ[k]
            for k in ("PATH", "LANG", "LC_ALL", "LD_LIBRARY_PATH", "GGML_BACKEND_PATH")
            if k in os.environ
        }
        env.update(HOME=tmp, OMP_NUM_THREADS=str(threads))
        child = subprocess.Popen(
            [binary, "-m", model.resolve(), "--host", path, *flags],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
        )
        engine = Llama(path)
        try:
            deadline = time.monotonic() + 360
            while child.poll() is None and time.monotonic() < deadline:
                try:
                    with engine.request("/health", timeout=4) as r:
                        if json.load(r)["status"] == "ok":
                            break
                except (RuntimeError, OSError, http.client.HTTPException):
                    pass
                time.sleep(0.5)
            else:
                raise RuntimeError(
                    "llama-server did not start. Check the binary, libraries and free memory."
                )
            yield engine
        finally:
            if child.poll() is None:
                child.terminate()
            try:
                child.wait(10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


@contextmanager
def load(args):
    if args.gguf:
        verify_gguf(args.gguf)
        with llama_server(args.llama_server, args.gguf, args.threads) as server:
            yield server
    else:
        yield Native(args)
