"""Synthetic comparisons. No private scores or weights are needed."""

import unittest

from tools.cache_study import batching as b


class LayoutTest(unittest.TestCase):
    def setUp(self):
        full = range(b.wino.ITEMS)
        self.labels = [1 + (i % 2) for i in full]

        def margin(i, ok):
            return 10, 10, 3, 1 if (self.labels[i] == 1) == ok else -1

        def cache(errors):
            return {i: margin(i, i not in errors) for i in full}

        self.old = {b.F16: cache({0, 1, 3}), b.Q8: cache({1}), b.Q4: cache({2, 3, 4})}
        self.new = {
            b.F16: cache({0, 3, 4}),
            b.Q8: cache({2, 3, 4}),
            b.Q4: cache({1, 2}),
        }
        self.old["serial"] = {i: self.new[b.F16][i] for i in b.wino.indices(6)}
        self.repeat = {i: self.old[b.F16][i] for i in b.wino.indices(0)}

    def test_schedule(self):
        self.assertEqual(len(b.TESTS), 19)
        self.assertEqual(b.TESTS[-1], b.wino.TESTS[0])
        self.assertEqual(b.TESTS[:-1], [(i, f, 1) for i, f, _ in b.wino.TESTS[:-1]])

    def test_same_opposite_and_unique(self):
        result = b.summarize(self.old, self.new, self.repeat, self.labels)
        pair = result["overall"]["within_layouts"][0]
        self.assertEqual((pair["cache"], pair["reference"]), (b.Q4, b.F16))
        self.assertEqual(
            pair["overlap"],
            {
                "both_gained": [0],
                "both_lost": [2],
                "opposite": [1, 4],
                "serial_only": [3],
                "batched_only": [],
            },
        )
        self.assertEqual(result["repeat_serial"]["identical_margins"], 24)
        self.assertEqual(result["repeat_batched"]["identical_margins"], 212)
        for k, r in enumerate(result["overall"]["across_layouts"]):
            self.assertEqual(r["items"], 1267)
            for key in ("correct", "reference_correct", "changed"):
                self.assertEqual(
                    r[key], sum(g["across_layouts"][k][key] for g in result["groups"])
                )
        self.assertEqual(result["overall"]["across_layouts"][0]["changed"], 2)

    def test_controls_can_disagree(self):
        self.repeat[0] = (10, 10, 3, 0)
        self.old["serial"][5] = (10, 10, 3, 0.12)
        result = b.summarize(self.old, self.new, self.repeat, self.labels)
        self.assertEqual(result["repeat_batched"]["ties"], [0])
        self.assertEqual(result["repeat_batched"]["gained"], [0])
        self.assertEqual(result["repeat_serial"]["lost"], [])
        self.assertEqual(result["repeat_serial"]["gained"], [5])
        self.assertEqual(result["repeat_serial"]["identical_margins"], 23)

    def test_coverage_and_identity(self):
        del self.new[b.Q8][2]
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            b.summarize(self.old, self.new, self.repeat, self.labels)
        self.new[b.Q8][2] = (10, 11, 3, 1)
        with self.assertRaisesRegex(ValueError, "Different prompts"):
            b.summarize(self.old, self.new, self.repeat, self.labels)
        with self.assertRaises(ValueError):
            b.summarize(self.old, self.new, {}, self.labels)
