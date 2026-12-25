"""Puli retrieval prompts, scoring and loader checks need no weights, network or GPU."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.puli.context import bundle, long_prompt, probe


class TestContext(unittest.TestCase):
    def test_prompts(self):
        for n in probe.SIZES:
            with self.subTest(n=n):
                text, meta = probe.example(n)
                self.assertEqual(len(text.splitlines()), meta["records"] + 4)
                self.assertTrue(all(text.count(code) == 1 for code in meta["expected"]))
                for i, label in enumerate(long_prompt.MARKS):
                    self.assertIn(f"Record {label} | code {meta['expected'][i]}.", text)
                self.assertEqual(meta["prompt_tokens"], n)

    def test_fixed_target_order_and_spare_space(self):
        text, meta = probe.example(1_000_000)
        self.assertEqual(meta["record_token_offsets"], [50_156, 500_064, 949_963])
        self.assertEqual(max(probe.SIZES) + long_prompt.REPLY, long_prompt.MAX)
        self.assertNotEqual(
            text, long_prompt.register(meta["records"], meta["pad"], 26)[0]
        )
        self.assertEqual(meta["expected"], probe.example(512)[1]["expected"])

    def test_grading(self):
        codes = ["987654", "346285", "207182"]
        answer = " ".join(codes)
        self.assertTrue(
            long_prompt.grade("\n" + "\t".join(codes) + " ", codes)["exact"]
        )
        self.assertFalse(long_prompt.grade("Answer " + answer, codes)["exact"])
        self.assertTrue(long_prompt.grade("Answer " + answer, codes)["codes_in_order"])
        self.assertFalse(long_prompt.grade(answer + " 234817", codes)["codes_in_order"])
        self.assertFalse(
            long_prompt.grade(" ".join(reversed(codes)), codes)["codes_in_order"]
        )
        self.assertEqual(
            long_prompt.grade("0987654 207182", codes)["found"], [False, False, True]
        )

    def test_report_requires_the_real_input_count_and_peak(self):
        _, data = probe.example(512)
        log = "Input tokens 512 Finished by stop\nTokens 24 Peak PyTorch GPU allocation in GB 8.25\n"
        row = probe.report(" ".join(data["expected"]), log, data)
        self.assertTrue(row["exact"])
        self.assertTrue(row["final_answer"])
        self.assertEqual(row["generated_tokens"], 24)
        missed = probe.report(
            "[No final answer within the token limit]\n",
            log.replace("stop", "budget").replace("Tokens 24 ", "Tokens 512 "),
            data,
        )
        self.assertFalse(missed["final_answer"])
        self.assertFalse(missed["exact"])
        self.assertEqual(missed["found"], [False, False, False])
        self.assertNotIn(data["expected"][0], json.dumps(row))
        for bad in [
            log + log,
            "",
            log.replace(" 512 ", " 511 "),
            log.replace("24 ", "513 "),
            log.replace("stop", "budget"),
            log.replace("8.25", "0.0"),
        ]:
            with self.assertRaises(ValueError):
                probe.report("", bad, data)

    def test_never_run_an_unverified_model(self):
        with tempfile.TemporaryDirectory() as td, patch("subprocess.run") as runner:
            path = Path(td)
            (path / "LICENSE-NAL.txt").write_text("different")
            with self.assertRaises(ValueError):
                probe.run(path, *probe.example(512))
            runner.assert_not_called()

    def test_bundle_is_stable(self):
        self.assertEqual(bundle.bundle(), bundle.bundle())
