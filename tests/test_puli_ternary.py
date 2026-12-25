"""Protect the distinction between a reply and a match, including streamed replies."""

import json
import unittest

from tools.puli.ternary import check


def event(text):
    return {"choices": [{"delta": {"content": text}, "finish_reason": None}]}


def stream(*items, done=True):
    blob = "".join("data: " + json.dumps(item) + "\r\n\r\n" for item in items)
    return (blob + ("data: [DONE]\n\n" if done else "")).encode()


class TernaryTest(unittest.TestCase):
    def test_stream_and_nonstream_match(self):
        usage = {"prompt_tokens": 12, "completion_tokens": 9}
        normal = {
            "choices": [{"message": {"content": "2, 5,8."}, "finish_reason": "stop"}],
            "usage": usage,
        }
        wire = stream(
            {"choices": [{"delta": {"reasoning_content": "private"}}]},
            event("2, "),
            event("5,8."),
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            {"choices": [], "usage": usage},
        )
        scored = check.score(check.parse(wire, True), "2,5,8", 12)
        self.assertEqual(
            scored,
            check.score(check.parse(json.dumps(normal).encode(), False), "2,5,8", 12),
        )
        self.assertTrue(scored["matched"])
        self.assertNotIn("private", repr(scored))
        with self.assertRaises(ValueError):
            check.score(normal, "2,5,8", 11)

    def test_incomplete_stream_and_tool_calls(self):
        with self.assertRaises(ValueError):
            check.parse(stream(event("42"), done=False), True)
        with self.assertRaises(ValueError):
            check.parse(stream({"choices": [{"delta": {"tool_calls": [{}]}}]}), True)

    def test_no_answer(self):
        result = {
            "choices": [
                {
                    "message": {"content": None, "reasoning_content": "42"},
                    "finish_reason": "length",
                }
            ],
            "usage": {"prompt_tokens": 21, "completion_tokens": check.CAP},
        }
        row = check.score(result, "42", 21)
        self.assertFalse(row["answered"])
        self.assertFalse(row["matched"])
        self.assertEqual(row["finish"], "length")

    def test_matches_only_whole_answers(self):
        for text, expected, want in [
            ("Siete. ", "siete", True),
            ("K7Q9", "k7q9", True),
            ("Answer 42", "42", False),
            ("3,2,7", "2,3,7", False),
        ]:
            self.assertEqual(check.normalize(text) == check.normalize(expected), want)
