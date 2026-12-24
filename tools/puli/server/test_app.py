"""Small deterministic tests without weights. Run next to app.py."""

from __future__ import annotations

import io
import json
import unittest
from datetime import date
from unittest.mock import patch

from app import MODEL, MODEL_15, App, Finish, encode
from engines import GGUF, Llama, Native, check_tokens, prompt_suffix, template_options

KEY = b"x" * 32
TURN = {"role": "user", "content": "Answer in Spanish."}


class Fixture:
    model_id = MODEL
    credit = GGUF
    layout = "test"
    context = 2048
    created = 1797980804

    def prepare(self, messages):
        self.latest = messages
        return [200000, 4, 5, 6, 7]

    def generate(self, ids, req):
        yield "Ma"
        yield "ñana"
        yield Finish(3, "stop")


class Chat(unittest.TestCase):
    def setUp(self):
        self.engine = Fixture()
        self.app = App(self.engine, KEY)

    def send(self, change=None, headers=None, raw=False):
        request = {"model": MODEL, "messages": [TURN], **(change or {})}
        body = encode(request)
        env = {
            "SERVER_PORT": "8123",
            "HTTP_HOST": "127.0.0.1:8123",
            "HTTP_AUTHORIZATION": "Bearer " + KEY.decode(),
            "CONTENT_LENGTH": str(len(body)),
            "CONTENT_TYPE": "application/json",
            "REQUEST_METHOD": "POST",
            "PATH_INFO": "/v1/chat/completions",
            "wsgi.input": io.BytesIO(body),
            **(headers or {}),
        }

        def start(status, headers):
            self.status = int(status.split()[0])
            self.headers = dict(headers)
            self.assertEqual(self.headers["X-Model-Credit"], self.engine.credit)
            self.assertEqual(self.headers["Cache-Control"], "no-store")

        response = self.app(env, start)
        if raw:
            return response
        body = b"".join(response)
        if self.headers["Content-Type"].startswith("text/event-stream"):
            events = [row.removeprefix(b"data: ") for row in body.split(b"\n\n") if row]
            self.assertEqual(events.pop(), b"[DONE]")
            return [json.loads(e) for e in events]
        return json.loads(body)

    def test_template_date_and_effort(self):
        with patch("engines.date") as dates:
            dates.today.return_value = date(2026, 12, 24)
            for release, key in (("1.0", "reasoning_strength"), ("1.5", "reasoning_effort")):
                self.assertEqual(
                    template_options(release),
                    {"current_date": "2026-12-24", key: "low"},
                )

    def test_release_specific_model_names(self):
        self.engine.model_id = MODEL_15
        self.assertIn("error", self.send())
        self.assertEqual(self.status, 404)
        self.assertEqual(self.send({"model": MODEL_15})["model"], MODEL_15)
        listing = self.send(
            headers={"REQUEST_METHOD": "GET", "PATH_INFO": "/v1/models"}
        )
        self.assertEqual(listing["data"][0]["id"], MODEL_15)
        stream = self.send({"model": MODEL_15, "stream": True})
        self.assertTrue(all(x["model"] == MODEL_15 for x in stream))
        self.engine.model_id = MODEL
        self.assertIn("error", self.send({"model": MODEL_15}))
        self.assertEqual(self.status, 404)

    def test_usage_and_content_match_the_stream(self):
        full = self.send()
        self.assertEqual(self.status, 200)
        result = self.send({"stream": True, "stream_options": {"include_usage": True}})
        self.assertEqual(len({x["id"] for x in result}), 1)
        self.assertEqual(result[-1]["choices"], [])
        self.assertEqual(result[-1]["usage"], full["usage"])
        self.assertTrue(all(x["usage"] is None for x in result[:-1]))
        self.assertEqual(result[-2]["choices"][0]["finish_reason"], "stop")
        self.assertEqual(full["usage"]["total_tokens"], 8)
        text = "".join(x["choices"][0]["delta"].get("content", "") for x in result[:-1])
        self.assertEqual(text, "Mañana")
        self.assertEqual(text, full["choices"][0]["message"]["content"])
        self.assertTrue(all("usage" not in x for x in self.send({"stream": True})))

    def test_history_is_only_from_this_request(self):
        first = [
            {"role": "system", "content": "Short replies."},
            TURN,
            {"role": "assistant", "content": "Sí."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Are "},
                    {"type": "text", "text": "you sure?"},
                ],
            },
        ]
        self.send({"messages": first, "max_completion_tokens": 8})
        self.assertEqual(
            self.engine.latest[-1], {"role": "user", "content": "Are you sure?"}
        )
        self.send()
        self.assertEqual(self.engine.latest, [TURN])

    def test_one_slot_releases_on_disconnect(self):
        gen = self.send({"stream": True}, raw=True)
        self.assertIn(b"assistant", next(gen))
        self.assertTrue(self.app.slot.locked())
        self.send()
        self.assertEqual(self.status, 429)
        self.assertTrue(
            self.send(headers={"REQUEST_METHOD": "GET", "PATH_INFO": "/health"})["busy"]
        )
        gen.close()
        self.assertFalse(self.app.slot.locked())
        self.send()
        self.assertEqual(self.status, 200)
        closed = []

        def generate(ids, req):
            try:
                yield "first"
                self.fail("generation continued after disconnect")
            finally:
                closed.append(True)

        self.engine.generate = generate
        gen = self.send(
            headers={"waitress.client_disconnected": lambda: True}, raw=True
        )
        self.assertEqual(list(gen), [])
        self.assertEqual(closed, [True])
        self.assertFalse(self.app.slot.locked())

    def test_reject_unsafe_or_unsupported_requests(self):
        for headers, code in [
            ({"HTTP_AUTHORIZATION": "Bearer wrong"}, 401),
            ({"HTTP_HOST": "elsewhere.test:8123"}, 403),
            ({"HTTP_ORIGIN": "https://elsewhere.test"}, 403),
            ({"CONTENT_TYPE": "text/plain"}, 415),
            ({"CONTENT_LENGTH": "10000000"}, 413),
            ({"PATH_INFO": "/v1/responses"}, 404),
        ]:
            self.send(headers=headers)
            self.assertEqual(self.status, code)
        for obj in (
            {"tools": []},
            {"stream": "false"},
            {"max_tokens": True},
            {"max_tokens": 2046},
            {"temperature": -1},
            {"seed": 1.5},
            {"store": True},
            {"n": 2},
            {"messages": []},
            {"messages": [{"role": "user", "content": "<|start|>"}]},
            {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]},
            {"messages": [TURN, TURN]},
            {"messages": [TURN, {"role": "assistant", "content": "x"}]},
            {"max_tokens": 1, "max_completion_tokens": 1},
            {"stream_options": {"include_usage": True}},
        ):
            self.assertIn("error", self.send(obj))
            self.assertEqual(self.status, 400)

    def test_failure_does_not_return_prompt(self):
        def fail(*args):
            raise RuntimeError("private message")

        self.engine.prepare = fail
        result = self.send()
        self.assertEqual(self.status, 500)
        self.assertNotIn("private message", repr(result))
        self.assertFalse(self.app.slot.locked())

    def test_prompt_and_output_guards(self):
        self.assertEqual(
            prompt_suffix("<|start|>assistant"), "<|start|>assistant to=user<|message|>"
        )
        with self.assertRaises(RuntimeError):
            prompt_suffix("bogus")
        for ids in ([], [1, 2], [200000, 200000, 3]):
            with self.assertRaises(RuntimeError):
                check_tokens(ids)
        self.assertEqual((Native.context, Llama.context), (8192, 2048))


if __name__ == "__main__":
    unittest.main()
