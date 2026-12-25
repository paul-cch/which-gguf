"""Prevent invalid joins between the PLE, loading and cache experiments."""

import copy
import re
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "tools/engram"
sys.path.insert(0, str(HERE))
import ple_answers as p


class QwenTablePairs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = p.pinned(p.DATA / "comparisons.json")
        cls.extra = p.pinned(p.DATA / "lazy.json")
        cls.bits = p.pinned(p.DATA / "verdicts.json")
        cls.old = p.pinned(p.DATA.parent / "winogrande-cache.json")

    def test_controls(self):
        doc = p.save(False)
        self.assertEqual(len(doc["models"]), 7)
        self.assertEqual(len(list(p.questions(doc))), 1267)
        self.assertEqual(len(list(p.summaries(doc))), 21)
        self.assertEqual(len(list(p.memory(doc))), 42)
        self.assertEqual(doc["models"][3]["bits"], doc["models"][6]["bits"])
        self.assertEqual(
            [x["correct"] for x in doc["models"]], [905, 901, 910, 916, 898, 893, 916]
        )

    def test_paired_score_digests(self):
        prior = copy.deepcopy(self.old)
        f16 = [r for r in prior["results"] if r["cache"] == "f16"]
        self.assertEqual(len(f16), 7)
        f16[1]["scores_sha256"] = f16[2]["scores_sha256"]
        with self.assertRaisesRegex(ValueError, "F16 control"):
            p.derive(self.report, self.bits, prior)

    def test_corrupted_verdict_even_with_identical_total(self):
        bits = copy.deepcopy(self.bits)
        q = bits["rows"]["Q1_0"]
        wrong = q.index("0")
        right = q.index("1")
        s = list(q)
        s[wrong], s[right] = "1", "0"
        bits["rows"]["Q1_0"] = "".join(s)
        with self.assertRaisesRegex(ValueError, "Changed result"):
            p.derive(self.report, bits, self.old)

    def test_extra_run_requires_same_scores_and_data(self):
        q = self.report["reports"]["Q1_0"]
        payload = self.extra["extra"][0]["lazy_bytes"]
        for key in ["scores_sha256", "lazy_bytes", "decoded", "items", "block", "mode"]:
            with self.subTest(key=key):
                extra = copy.deepcopy(self.extra)
                extra["extra"][2][key] = None
                with self.assertRaises(ValueError):
                    p.loading(q, extra, payload)

    def test_report_and_standalone(self):
        body = p.offline().decode()
        self.assertEqual(body.count("data:text/csv;base64,"), 3)
        self.assertIn("connect-src 'none'", body)
        self.assertNotIn("unsafe-inline", body)
        for tag in ["script", "style"]:
            (content,) = re.findall(f"<{tag}>(.*?)</{tag}>", body, re.DOTALL)
            self.assertIn(p.pin(content), body)
        self.assertNotIn("<script defer", body)


if __name__ == "__main__":
    unittest.main()
