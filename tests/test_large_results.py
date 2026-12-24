"""Check the large-model cache comparisons against every captured reading."""

import copy
import json
import unittest

from tools.cache_study import large_results as results


class LargeResultsTests(unittest.TestCase):
    def test_equal_and_unequal_swaps(self):
        for model, expected in [
            ("glimmer", (52, 52, 0, 46.3125, 46.3125)),
            ("qwen4", (30, 20, 63.09375, 89.8125, 87.3125)),
        ]:
            data = copy.deepcopy(results.large.SPEC["models"][model])
            grid = results.layout(data)
            base = grid["f16", "f16"]
            self.assertEqual(
                tuple(
                    byte_count / 2**20
                    for byte_count in (
                        base["key_bytes"],
                        base["value_bytes"],
                        base["recurrent_bytes"],
                        grid["q8_0", "q4_0"]["context_bytes"],
                        grid["q4_0", "q8_0"]["context_bytes"],
                    )
                ),
                expected,
            )
            data["context_bytes"]["q8_0:q4_0"] += 1
            with self.assertRaises(ValueError):
                results.layout(data)

    def test_no_direction_for_display_ties(self):
        a = {"repo_id": "test", "revision": "same", "quant": "q", "ppl": 7.1}
        a.update(dict.fromkeys(results.mixed.READINGS[:4], 7.1))
        self.assertEqual(results.pair(a, a)["unresolved"], 4)
        b = {**a, **dict.fromkeys(results.mixed.READINGS[:4], 7.3), "ppl": 7.3}
        self.assertEqual(results.pair(a, b)["lower"], 4)
        b["revision"] = "different"
        with self.assertRaises(ValueError):
            results.pair(a, b)

    def test_report_and_each_primary_pair(self):
        doc = json.loads(results.REPORT.read_bytes())
        rows, summary = results.export(doc)
        self.assertEqual(len(rows), 18)
        for group, expected in zip(
            summary["results"],
            [(7.0605, 7.0765, 7.0820), (6.7555, 6.7781, 6.7715)],
            strict=True,
        ):
            self.assertEqual(
                tuple(group["cells"][i]["ppl"] for i in [0, 5, 7]), expected
            )
            self.assertAlmostEqual(group["paired"]["ratio"], expected[1] / expected[2])
            self.assertEqual(
                (group["paired"]["lower"], group["paired"]["higher"]), (2, 2)
            )
        self.assertEqual(results.mixed.csv_bytes(rows), results.CSV.read_bytes())

    def test_reject_incomplete_or_inconsistent_measurements(self):
        doc = json.loads(results.REPORT.read_bytes())
        for field, value in [
            ("ppl", 0),
            ("kv_mib", -1),
            ("context_bytes", 0),
            ("peak_kib", 0),
            ("key_type", "q8_0"),
            ("log_sha256", "missing"),
            ("cumulative_ppl", [2.0]),
        ]:
            changed = copy.deepcopy(doc)
            changed["results"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                results.export(changed)
        doc["results"].pop()
        with self.assertRaises(ValueError):
            results.export(doc)
