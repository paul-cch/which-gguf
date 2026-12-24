"""Check thresholds, control assignments and published cache-study consistency."""

import copy
import hashlib
import json
import unittest

from tools.cache_study import control_results as controls


class CacheControlTests(unittest.TestCase):
    def test_exact_displayed_cutoff_keeps_ties_and_excludes_rotation_off(self):
        def cell(key, value, ppl, size, off=0):
            return {
                "key_type": key,
                "value_type": value,
                "ppl": ppl,
                "kv_bytes": size,
                "rotation_disabled": off,
            }

        rows = [
            cell("f16", "f16", 12.3400, 64),
            cell("q8_0", "q4_0", 12.5868, 26),
            cell("q4_0", "q8_0", 12.5810, 26),
            cell("q4_0", "q4_0", 12.5869, 18),
            cell("q4_0", "q4_0", 11.4311, 18, 1),
        ]
        self.assertEqual(controls.minimum(rows), [("q8_0", "q4_0"), ("q4_0", "q8_0")])
        self.assertEqual(controls.minimum(rows, 1), [("f16", "f16")])
        self.assertEqual(controls.minimum(rows, 3), [("q4_0", "q4_0")])
        for bad in (-1, 101, True, 0.2):
            with self.assertRaises(ValueError):
                controls.minimum(rows, bad)

    def test_all_controls(self):
        rows = controls.mixed.decode(controls.CSV)
        meta = controls.report(rows)
        self.assertEqual(len(rows), 33)
        self.assertEqual(sum(r["predictions"] for r in rows), 270072)
        self.assertEqual(
            meta["csv_sha256"], hashlib.sha256(controls.CSV.read_bytes()).hexdigest()
        )
        printed = json.loads(
            controls.BROWSER.read_text()
            .removeprefix("window.KV_CONTROLS=")
            .removesuffix(";\n")
        )
        self.assertEqual(json.loads(json.dumps(meta)), printed)
        self.assertEqual(len(meta["results"]), 3)
        for group in meta["results"]:
            self.assertEqual(sum(x["off"] for x in group["settings"]), 6)
            self.assertEqual(len(group["settings"]), 20)
            self.assertEqual(
                sum(group["rotation"][k] for k in ("lower", "higher", "unresolved")), 8
            )
            self.assertTrue(group["minimum"])
        for attr, n in [
            ("rotation_disabled", 1),
            ("kv_bytes", 0),
            ("rotation_k", 0),
            ("ppl", 0),
            ("file_sha256", "changed"),
        ]:
            copy_rows = copy.deepcopy(rows)
            copy_rows[0][attr] = n
            with self.subTest(attr=attr), self.assertRaises(ValueError):
                controls.report(copy_rows)
