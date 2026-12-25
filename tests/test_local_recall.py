"""Count and grade locally without connecting to any service."""

import json
import re
import sys
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/puli/context"))
import local_recall as testkit


class FakeServer:
    def __init__(self):
        self.bodies = []
        self.run = []
        self.usage_delta = 0

    def request(self, path, body=None):
        if path == "/props":
            return {"default_generation_settings": {"n_ctx": 4096}}
        text = body["messages"][0]["content"]
        n = 71 + 19 * text.count("Record ")
        if path == testkit.COUNT:
            self.bodies.append(body)
            return {"input_tokens": n}
        if path != testkit.CHAT or body not in self.bodies:
            raise AssertionError("Only generate with a counted body.")
        self.run.append(body)
        values = re.findall(r"Record [A-Za-z]+ \| code (\d{6})\.", text)
        return {
            "usage": {"prompt_tokens": n + self.usage_delta, "completion_tokens": 12},
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": " ".join(values),
                        "reasoning_content": "excluded",
                    },
                }
            ],
        }


def options(**kw):
    return Namespace(
        **(
            {
                "ctx": None,
                "published": None,
                "seed": 32,
                "reply": 512,
                "run": False,
                "compare": False,
            }
            | kw
        )
    )


class LocalRecall(unittest.TestCase):
    def test_exact_capacity_counts_for_both_sides_of_boundary(self):
        s = FakeServer()
        with self.assertRaisesRegex(ValueError, "3,586"):
            testkit.check_server(s, options(published=2048, run=True))
        self.assertEqual(len(s.run), 0)
        right = testkit.check_server(s, options(published=2048, reply=510, run=True))
        self.assertEqual(len(s.run), 1)
        self.assertEqual(right["reply_cap"] + right["prompt_tokens"], 4096)
        self.assertTrue(right["exact"])
        self.assertEqual(right["found"], [True] * 3)
        self.assertNotIn("excluded", json.dumps(right))
        self.assertNotIn("697636", json.dumps(right))

    def test_private_generation_repeats_only_the_input(self):
        s = FakeServer()
        first = testkit.check_server(s, options())
        self.assertFalse(s.run)
        self.assertLessEqual(len(s.bodies), 7)
        self.assertLessEqual(first["prompt_tokens"] + first["reply_cap"], 2048)
        self.assertGreater(first["prompt_tokens"], 1500)
        second = testkit.check_server(s, options(run=True))
        self.assertEqual(first["prompt_sha256"], second["prompt_sha256"])
        self.assertEqual(len(s.run), 1)
        self.assertTrue(second["exact"])
        self.assertNotEqual(
            first["prompt_sha256"],
            testkit.check_server(s, options(seed=0))["prompt_sha256"],
        )

    def test_refuse_truncation(self):
        s = FakeServer()
        s.usage_delta = -1
        with self.assertRaisesRegex(ValueError, "No score"):
            testkit.check_server(s, options(run=True))
        self.assertEqual(len(s.run), 1)

    def test_context_limit(self):
        s = FakeServer()
        for args in [
            options(ctx=8192, run=True),
            options(ctx=256, run=True),
            options(ctx=540, run=True),
        ]:
            with self.assertRaises(ValueError):
                testkit.check_server(s, args)
        self.assertFalse(s.run)

    def test_empty_final_channel_never_scores_reasoning(self):
        codes = ["111111", "222222", "333333"]
        answer = {
            "role": "assistant",
            "content": None,
            "reasoning_content": " ".join(codes),
        }
        result = {
            "choices": [{"finish_reason": "length", "message": answer}],
            "usage": {"completion_tokens": 512, "prompt_tokens": 1000},
        }
        report = testkit.score(result, codes, {"reply_cap": 512, "prompt_tokens": 1000})
        self.assertEqual(report["found"], [False] * 3)
        self.assertFalse(report["final_answer"])

    def test_no_redirects(self):
        with patch("http.client.HTTPConnection") as conn:
            conn.return_value.getresponse.return_value.status = 302
            with self.assertRaisesRegex(ValueError, "302"):
                testkit.Server(9911, 3).request("/props")
            conn.assert_called_once_with("127.0.0.1", 9911, timeout=3)
            conn.return_value.close.assert_called_once()

    def test_compare_without_inference(self):
        s = FakeServer()
        d = testkit.compare(s, 512)
        self.assertEqual(
            [x["published_prompt"] for x in d["counts"]], list(testkit.PUBLISHED)
        )
        self.assertFalse(any(x["fits"] for x in d["counts"]))
        self.assertEqual(len(s.bodies), 4)
        self.assertFalse(s.run)
