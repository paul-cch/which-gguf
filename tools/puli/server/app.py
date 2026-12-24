"""Small, text-only OpenAI Chat Completions interface for local Puli inference."""

from __future__ import annotations

import hmac
import json
import math
import secrets
import threading
import time
from dataclasses import dataclass
from http import HTTPStatus

MODEL = "loyal-puli-30b"
MODEL_15 = "loyal-puli-1.5-30b"
MAX_BYTES = 512 * 1024
ALLOWED = {
    "model",
    "messages",
    "stream",
    "stream_options",
    "max_tokens",
    "max_completion_tokens",
    "temperature",
    "seed",
    "n",
    "top_p",
    "frequency_penalty",
    "presence_penalty",
    "stop",
    "store",
}


class Invalid(Exception):
    """Only fixed, user-facing messages go in this exception."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Request:
    messages: list[dict[str, str]]
    limit: int
    temperature: float
    seed: int | None
    stream: bool
    usage: bool


@dataclass(frozen=True)
class Finish:
    tokens: int
    reason: str


def text(value):
    if isinstance(value, list):
        if not all(
            isinstance(part, dict)
            and set(part) == {"type", "text"}
            and part["type"] == "text"
            and isinstance(part["text"], str)
            for part in value
        ):
            raise Invalid("Only text content is supported.")
        value = "".join(part["text"] for part in value)
    if (
        not isinstance(value, str)
        or not value.strip()
        or "<|" in value
        or "\0" in value
    ):
        raise Invalid("Use nonempty plain text without chat control tokens.")
    try:
        value.encode("utf-8")
    except UnicodeError:
        raise Invalid("Send valid Unicode text.") from None
    return value


def conversation(data):
    if not isinstance(data, list) or not 1 <= len(data) <= 128:
        raise Invalid("Send 1 to 128 text messages.")
    expected, messages = "user", []
    for i, message in enumerate(data):
        if not isinstance(message, dict) or set(message) != {"role", "content"}:
            raise Invalid("Each message needs only role and content.")
        role = message["role"]
        if not (i == 0 and role == "system"):
            if role != expected:
                raise Invalid(
                    "After an optional system message, alternate user and assistant."
                )
            expected = "assistant" if role == "user" else "user"
        messages.append({"role": role, "content": text(message["content"])})
    if messages[-1]["role"] != "user":
        raise Invalid("End the conversation with a user message.")
    if sum(len(m["content"]) for m in messages) >= 100000:
        raise Invalid("Shorten the conversation to fewer than 100,000 characters.")
    return messages


def parse(data, context, model):
    if not isinstance(data, dict) or data.keys() - ALLOWED:
        raise Invalid(
            "Use only the documented chat options. Tools and images are unsupported."
        )
    if data.get("model") != model:
        raise Invalid(f"Use model {model}.", 404)
    if "max_tokens" in data and "max_completion_tokens" in data:
        raise Invalid("Specify just one output limit.")
    limit = data.get("max_completion_tokens", data.get("max_tokens", 128))
    if type(limit) is not int or not 1 <= limit < context:
        raise Invalid("Choose a positive output limit below the context size.")
    t = data.get("temperature", 0)
    if type(t) not in (int, float) or not 0 <= t <= 2 or not math.isfinite(t):
        raise Invalid("Temperature must be a number from 0 to 2.")
    seed = data.get("seed")
    if seed is not None and (type(seed) is not int or not 0 <= seed < 2**32 - 1):
        raise Invalid("Choose an integer seed from 0 to 4294967294.")
    for name, default in (
        ("n", 1),
        ("top_p", 1),
        ("frequency_penalty", 0),
        ("presence_penalty", 0),
    ):
        v = data.get(name, default)
        if type(v) not in (int, float) or v != default:
            raise Invalid("Only one result, top_p=1 and zero penalties are supported.")
    if data.get("stop") not in (None, []) or data.get("store", False) is not False:
        raise Invalid("Custom stops and server-side storage are unsupported.")
    stream = data.get("stream", False)
    options = data.get("stream_options")
    if type(stream) is not bool:
        raise Invalid("stream must be true or false.")
    if options is None:
        options = {}
    if (
        not isinstance(options, dict)
        or set(options) - {"include_usage"}
        or options
        and not stream
        or type(options.get("include_usage", False)) is not bool
    ):
        raise Invalid("For streaming, the only option is a boolean include_usage.")
    return Request(
        conversation(data.get("messages")),
        limit,
        float(t),
        seed,
        stream,
        options.get("include_usage", False),
    )


def encode(data):
    return json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()


def event(item):
    return b"data: " + encode(item) + b"\n\n"


DONE = b"data: [DONE]\n\n"


def error(message, status):
    kind = {
        401: "authentication_error",
        429: "rate_limit_error",
        500: "server_error",
    }.get(status, "invalid_request_error")
    return {"error": {"message": message, "type": kind, "param": None, "code": None}}


class App:
    def __init__(self, engine, key=None):
        self.engine = engine
        self.key = key
        self.slot = threading.Lock()

    def authorize(self, env):
        host = env.get("HTTP_HOST", "").lower()
        port = env.get("SERVER_PORT")
        if host not in (f"127.0.0.1:{port}", f"localhost:{port}") or env.get(
            "HTTP_ORIGIN"
        ):
            raise Invalid("Use a local client on the loopback address.", 403)
        if self.key:
            auth = env.get("HTTP_AUTHORIZATION", "").encode("latin-1")
            if not hmac.compare_digest(auth, b"Bearer " + self.key):
                raise Invalid("Provide the server's bearer key.", 401)

    def read(self, env):
        if (
            env.get("CONTENT_TYPE", "").split(";", 1)[0].strip().lower()
            != "application/json"
        ):
            raise Invalid("Send application/json.", 415)
        try:
            n = int(env.get("CONTENT_LENGTH") or "0")
            if not 0 < n <= MAX_BYTES:
                raise Invalid("Send a nonempty JSON body of up to 512 KiB.", 413)
            data = json.loads(env["wsgi.input"].read(n).decode("utf-8"))
        except (ValueError, RecursionError):
            raise Invalid("Could not read the JSON body.") from None
        return parse(data, self.engine.context, self.engine.model_id)

    def __call__(self, env, start_response):
        # The WSGI server closes the iterator on disconnect, releasing the model.
        streaming = False

        def start(status=200, sse=False):
            headers = [
                (
                    "Content-Type",
                    "text/event-stream; charset=utf-8" if sse else "application/json",
                ),
                ("X-Model-Credit", self.engine.credit),
                ("Cache-Control", "no-store"),
                ("X-Content-Type-Options", "nosniff"),
            ]
            start_response(f"{status} {HTTPStatus(status).phrase}", headers)

        try:
            self.authorize(env)
            method, path = env["REQUEST_METHOD"], env["PATH_INFO"]
            if method == "GET" and path in ("/health", "/v1/models"):
                model = {
                    "id": self.engine.model_id,
                    "object": "model",
                    "owned_by": "LoyalAI",
                    "created": self.engine.created,
                    "context_window": self.engine.context,
                    "layout": self.engine.layout,
                    "credit": self.engine.credit,
                }
                start()
                yield encode(
                    {"object": "list", "data": [model]}
                    if path == "/v1/models"
                    else {
                        "status": "ok",
                        "model": self.engine.model_id,
                        "busy": self.slot.locked(),
                        "layout": self.engine.layout,
                    }
                )
                return
            if (method, path) != ("POST", "/v1/chat/completions"):
                raise Invalid("Use /v1/models or /v1/chat/completions.", 404)
            req = self.read(env)
            if not self.slot.acquire(blocking=False):
                raise Invalid(
                    "The model is busy. Retry when the current request ends.", 429
                )
            try:
                ids = self.engine.prepare(req.messages)
                if len(ids) + req.limit > self.engine.context:
                    raise Invalid(
                        f"Prompt and output limit exceed {self.engine.context} tokens."
                    )
                base = {
                    "id": "chatcmpl-" + secrets.token_hex(12),
                    "created": int(time.time()),
                    "model": self.engine.model_id,
                }
                chunk = {**base, "object": "chat.completion.chunk"}
                if req.usage:
                    chunk["usage"] = None

                def piece(delta, reason=None):
                    return event(
                        {
                            **chunk,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": delta,
                                    "finish_reason": reason,
                                    "logprobs": None,
                                }
                            ],
                        }
                    )

                if req.stream:
                    start(sse=True)
                    streaming = True
                    yield piece({"role": "assistant", "content": ""})
                disconnected = env.get("waitress.client_disconnected", lambda: False)
                parts = []
                end = None
                events = self.engine.generate(ids, req)
                try:
                    for part in events:
                        if disconnected():
                            return
                        if isinstance(part, Finish):
                            end = part
                            break
                        if part:
                            if streaming:
                                yield piece({"content": part})
                            else:
                                parts.append(part)
                finally:
                    events.close()
                if (
                    not end
                    or end.reason not in ("length", "stop")
                    or not 1 <= end.tokens <= req.limit
                ):
                    raise RuntimeError("Unexpected completion summary")
                usage = {
                    "prompt_tokens": len(ids),
                    "completion_tokens": end.tokens,
                    "total_tokens": len(ids) + end.tokens,
                }
                if streaming:
                    yield piece({}, end.reason)
                    if req.usage:
                        yield event({**chunk, "choices": [], "usage": usage})
                    yield DONE
                else:
                    message = {"role": "assistant", "content": "".join(parts)}
                    response = encode(
                        {
                            **base,
                            "object": "chat.completion",
                            "usage": usage,
                            "choices": [
                                {
                                    "index": 0,
                                    "message": message,
                                    "finish_reason": end.reason,
                                    "logprobs": None,
                                }
                            ],
                        }
                    )
                    start()
                    yield response
            finally:
                self.slot.release()
        except Exception as exc:
            status = exc.status if isinstance(exc, Invalid) else 500
            result = error(
                str(exc) if isinstance(exc, Invalid) else "Local inference failed.",
                status,
            )
            if streaming:
                yield event(result)
                yield DONE
            else:
                start(status)
                yield encode(result)
