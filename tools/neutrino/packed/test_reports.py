"""Check the real report shapes and distinguish truncation from an API error."""

from __future__ import annotations

import hashlib
import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify as v

chat = v.chat


class Reports(unittest.TestCase):
    def setUp(self):
        self.report = v.read(v.PACKED / "chat.json")
        self.rows = self.report["results"]

    def test_limit_is_not_a_pass(self):
        self.assertEqual(chat.summarize(self.rows)["reached_limit"], ["copy"])
        self.assertEqual(chat.summarize(self.rows)["exact"], 7)
        self.rows[2]["exact"] = True
        with self.assertRaisesRegex(ValueError, "digest"):
            chat.summarize(self.rows)

    def test_short_length_finish_or_absent_stream(self):
        self.rows[2]["output_tokens"] = 11
        with self.assertRaisesRegex(ValueError, "copy"):
            chat.summarize(self.rows)
        self.rows[2]["output_tokens"] = 12
        with self.assertRaises(ValueError):
            chat.summarize(self.rows[:-1])

    def test_one_changed_vector(self):
        doc = v.read(v.PACKED / "paired.json")
        doc["cases"]["copy"]["programs"]["avx2"]["steps"][11]["logits_sha256"] = (
            "0" * 64
        )
        with self.assertRaisesRegex(ValueError, "Different scores"):
            v.paired(doc)

    def test_local_client_sends_only_the_eight_requests(self):
        calls = []

        def fake(port, route, body=None):
            self.assertEqual(port, 8080)
            if route == "/health":
                return {"status": "ok"}
            self.assertEqual(route, "/v1/chat/completions")
            name, turns, expected = chat.EXAMPLES[len(calls)]
            self.assertEqual(body["messages"], chat.smoke.messages(turns))
            self.assertEqual(body["max_tokens"], 12)
            self.assertEqual(body["temperature"], 0)
            self.assertEqual(body["stream"], name == "stream")
            row = self.rows[len(calls)]
            calls.append(name)
            reply = "test output" if name == "copy" else expected
            return {
                "choices": [
                    {"message": {"content": reply}, "finish_reason": row["finish"]}
                ],
                "usage": {
                    "prompt_tokens": row["prompt_tokens"],
                    "completion_tokens": row["output_tokens"],
                },
            }

        refs = v.read(v.HERE.parent / "references.json")["cases"]
        with (
            patch.object(chat, "local", fake),
            patch.object(chat.smoke, "request"),
            patch.object(chat.smoke, "check_inputs", return_value=refs),
            redirect_stdout(io.StringIO()),
        ):
            report = chat.run()
        self.assertEqual(len(calls), 8)
        self.assertEqual(report["summary"], self.report["summary"])
        self.assertNotIn("test output", json.dumps(report))
        self.assertEqual(
            report["results"][2]["trimmed_answer_sha256"],
            hashlib.sha256(b"test output").hexdigest(),
        )


if __name__ == "__main__":
    unittest.main()
