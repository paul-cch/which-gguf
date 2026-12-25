"""Exercise the paired decision checks on synthetic inputs without model downloads."""

from __future__ import annotations

import copy
import unittest

from tools.cache_study import wino_results as public

w = public.wino


def example():
    runs = []
    for i, (block, fmt, lanes) in enumerate(w.TESTS):
        n, tokens, targets, longest = w.PLAN[block]
        runs.append(
            {
                "block": block,
                "cache": fmt,
                "sequences": lanes,
                "items": n,
                "decoded": tokens,
                "scored": targets,
                "longest": longest,
                "status": "ok",
                "exit": 0,
                "stop": None,
                "peak_kib": 100,
                "seconds": 4.5,
                "batches": 2 * n,
                "log_sha256": f"{i:064x}",
                "scores_sha256": f"{i + 200:064x}",
            }
        )
    labels = [1] * w.ITEMS
    flags = {i: (1 if i % 4 else -1) for i in range(w.ITEMS)}
    rows = {fmt: {i: (3, 2, 2, x) for i, x in flags.items()} for fmt in w.FORMATS}
    for fmt, ids in ((w.Q8, (0, 7, 9)), (w.Q4, (0, 7, 8, 24, 39, 43))):
        for i in ids:
            rows[fmt][i] = (3, 2, 2, -flags[i])
    rows[w.Q4][24] = (3, 2, 2, 0)
    rows["serial"] = {i: rows[w.F16][i] for i in range(w.CONTROL)}
    rows["serial"][0] = (3, 2, 2, 0)
    return dict(
        **w.protocol("a" * 64), results=runs, omitted=[], **w.summarize(rows, labels)
    )


class WinoReportTests(unittest.TestCase):
    def setUp(self):
        self.report = example()

    def test_control_does_not_contribute_to_main_count(self):
        rows, browser = public.export(self.report)
        self.assertEqual(len(rows), 7 * 4)
        self.assertEqual(rows[0]["items"], 1267)
        self.assertEqual(sum(r["items"] for r in rows[4::4]), 1267)
        self.assertEqual(rows[2]["net"], 0)
        self.assertEqual(rows[2]["changed"], 6)
        self.assertEqual(rows[3]["gained"], 3)
        self.assertEqual(rows[3]["lost"], 2)
        self.assertEqual(browser["serial_f16"]["reference_correct"], 18)
        self.assertEqual(browser["serial_f16"]["correct"], 19)
        self.assertEqual(browser["overall"][2]["ties"], [24])
        self.assertNotIn("results", browser)

    def test_binary_pairing_rejects_relabelled_changes(self):
        self.report["overall"][3]["gained"] = [8, 9, 25]
        with self.assertRaisesRegex(ValueError, "Incompatible decisions"):
            public.export(self.report)

    def test_block_totals_cannot_be_substituted(self):
        for row in self.report["blocks"][2]:
            row["correct"] += 1
        with self.assertRaisesRegex(ValueError, "Groups do not reproduce"):
            public.export(self.report)

    def test_changes_must_be_in_their_group(self):
        self.report["blocks"][0][1]["gained"] = [1]
        with self.assertRaisesRegex(ValueError, "out-of-group"):
            public.export(self.report)

    def test_serial_reference_must_agree_on_known_changes(self):
        self.report["serial_f16"]["gained"] = [7]
        with self.assertRaisesRegex(ValueError, "Contradictory"):
            public.export(self.report)

    def test_exact_ties_cannot_flip_both_ways(self):
        self.report["overall"][0]["ties"] = [24]
        with self.assertRaisesRegex(ValueError, "Inconsistent ties"):
            public.export(self.report)

    def test_control_accuracy_must_be_attainable(self):
        self.report["serial_f16"]["correct"] = 1
        with self.assertRaisesRegex(ValueError, "Impossible serial"):
            public.export(self.report)

    def test_bad_inputs_or_runs_are_rejected(self):
        for field in (
            "scores_sha256",
            "batches",
            "sequences",
            "longest",
            "peak_kib",
            "decoded",
            "scored",
        ):
            bad = copy.deepcopy(self.report)
            bad["results"][0][field] = 0
            with self.subTest(field=field), self.assertRaises(ValueError):
                public.export(bad)
        for k, v in (
            ("omitted", [[0, "f16", 8]]),
            ("input_sha256", "9" * 64),
            ("private_text", "test"),
        ):
            with self.subTest(field=k), self.assertRaises(ValueError):
                public.export({**self.report, k: v})
