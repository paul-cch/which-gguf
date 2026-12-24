"""Verify the additional same-format cache comparisons without any model files."""

import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tools.cache_study import uniform as u


class UniformTests(unittest.TestCase):
    def test_baselines_and_ratio_by_window_and_passage(self):
        rows = {}
        for n, base, factor in [(2048, 3, 1.01), (16384, 2, 1.02)]:
            for fmt, penalty in [("f16", 1), ("q8_0", 1.001), ("q4_0", factor)]:
                rows[n, fmt] = [
                    (i, i if fmt != "q4_0" or i else 1, math.log(base * penalty))
                    for i in range(u.m.COUNT)
                ]
        answer = u.compare("qwen4", rows)
        self.assertEqual(len(answer["settings"]), 4)
        self.assertEqual(len(answer["comparisons"]), 10)
        for setting in answer["settings"]:
            self.assertEqual(setting["predictions"], 4092)
            self.assertEqual(len(setting["passages"]), 4)
            self.assertEqual(setting["lost"], int(setting["key_type"] == "q4_0"))
            self.assertEqual(setting["lost"], setting["changed"])
        for row in answer["comparisons"]:
            self.assertAlmostEqual(
                row["ratio"], 1.02 / 1.01 if row["cache"] == "q4_0" else 1
            )
        rows[16384, "q8_0"][0] = (1, 1, 0)
        with self.assertRaisesRegex(ValueError, "Target tokens differ"):
            u.compare("qwen4", rows)
        rows.pop((2048, "q4_0"))
        with self.assertRaisesRegex(ValueError, "Incomplete grid"):
            u.compare("qwen4", rows)

    def test_output_must_be_separate_from_previous_run(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for ref, out in [
                (folder, folder),
                (folder / "reference", folder),
                (folder, folder / "next"),
            ]:
                args = SimpleNamespace(model="qwen4", reference=ref, out=out)
                with patch.object(u.resource, "setrlimit"), patch.object(u.os, "umask"):
                    with self.assertRaisesRegex(ValueError, "separate folders"):
                        u.run(args)
            self.assertFalse(list(folder.iterdir()))
