"""Check scoring arithmetic and coverage on synthetic data without model files."""

import itertools
import tempfile
import unittest
from pathlib import Path

from tools.cache_study import wino as study


class WinoTests(unittest.TestCase):
    def test_paired_coverage_and_order(self):
        self.assertEqual(set(study.ORDER), set(itertools.permutations(study.FORMATS)))
        for fmt in study.FORMATS:
            indices = [
                item
                for i, f, n in study.TESTS
                if f == fmt and n == 8
                for item in study.indices(i)
            ]
            self.assertEqual(sorted(indices), list(range(1267)))
        self.assertEqual(study.indices(6), list(range(24)))
        self.assertEqual(
            tuple(map(sum, zip(*study.PLAN[:6])))[:3], (1267, 53111, 14200)
        )
        with self.assertRaisesRegex(ValueError, "pinned"):
            study.prepare(b"0,prefix _ suffix,A,B,1\n")

    def test_scored_rows_preserve_pairing_and_margin(self):
        header = "item\tchoice\tprefix\ttargets\tnll\n"
        raw = ["0\t2\t4\t3\t5.25", "0\t1\t3\t3\t7.5"]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "scores.tsv"

            def parse(rows):
                path.write_text(header + "\n".join(rows) + "\n")
                return study.parse_scores(
                    path, [92], dict(items=1, decoded=11, scored=6, longest=7)
                )

            self.assertEqual(parse(raw), {92: (3, 4, 3, -2.25)})
            for bad in [
                raw[:1],
                raw[:1] * 2,
                [raw[0], raw[1].replace("7.5", "nan")],
                [raw[0].replace("4\t3", "4\t2"), raw[1].replace("3\t3", "3\t4")],
            ]:
                with self.assertRaises(ValueError):
                    parse(bad)

    def test_correct_gains_losses_and_ties(self):
        reference = {0: (4, 4, 5, 0.2), 1: (5, 6, 3, -0.1), 2: (3, 4, 5, -0.2)}
        alternative = {0: (4, 4, 5, -0.2), 1: (5, 6, 3, 0.0), 2: (3, 4, 5, -0.3)}
        out = study.compare(alternative, reference, [1, 1, 1])
        self.assertEqual(
            out, dict(items=3, correct=1, changed=2, gained=[1], lost=[0], ties=[1])
        )
        alternative[2] = (3, 4, 4, -0.3)
        with self.assertRaisesRegex(ValueError, "Different prompts"):
            study.compare(alternative, reference, [1, 1, 1])

    def test_serial_reference_stays_separate(self):
        labels = [1] * study.ITEMS
        groups = {
            f: {i: (2, 2, 5, 0.5) for i in range(study.ITEMS)} for f in study.FORMATS
        }
        groups[study.Q4][100] = (2, 2, 5, -0.02)
        groups["serial"] = {i: (2, 2, 5, -0.1) for i in range(study.CONTROL)}
        out = study.summarize(groups, labels)
        self.assertEqual(out["serial_f16"]["changed"], 24)
        self.assertEqual(out["overall"][2]["lost"], [100])
        self.assertEqual(sum(block[2]["correct"] for block in out["blocks"]), 1266)
        del groups[study.Q8][100]
        with self.assertRaisesRegex(ValueError, "Missing evaluation"):
            study.summarize(groups, labels)
