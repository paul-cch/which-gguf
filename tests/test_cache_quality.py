"""Recompute the page measures directly from the paired, grouped measurements."""

import hashlib
import itertools
import json
import math
import unittest
from collections import defaultdict

import pyarrow.parquet as pq

from tools.cache_study import analyze


class CacheTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = json.loads((analyze.ROOT / "docs/catalog.json").read_bytes())
        cls.path = analyze.DATA / "cache-study.csv"
        cls.rows = analyze.read(cls.path)
        cls.web = json.loads((analyze.WEB / "quality.json").read_bytes())

    def test_artifacts_match(self):
        self.assertEqual(
            self.web["csv_sha256"], hashlib.sha256(self.path.read_bytes()).hexdigest()
        )
        decoded = pq.read_table(analyze.DATA / "cache_quality.parquet").to_pylist()
        self.assertEqual(decoded, self.rows)
        summary = analyze.report(self.rows, self.index)
        for key in summary:
            self.assertEqual(self.web[key], summary[key], key)

    def test_disagreeing_inputs_and_buffers_rejected(self):
        bad = [
            {"input_sha256": "0" * 64},
            {"file_sha256": "1" * 64},
            {"predictions": 127},
            {"sum_kl_nats": float("nan")},
            {"loaded_buffer_bytes": self.rows[0]["loaded_buffer_bytes"] + 1},
        ]
        for change in bad:
            with self.subTest(change=change), self.assertRaises(ValueError):
                analyze.validate([self.rows[0] | change, *self.rows[1:]], self.index)
        for broken in (self.rows[:-1], [self.rows[1], *self.rows[1:]]):
            with self.assertRaises(ValueError):
                analyze.validate(broken, self.index)

    def test_averages_and_differences_by_model(self):
        groups = defaultdict(list)
        for row in self.rows:
            groups[row["repo_id"], row["quant"], row["kv_type"]].append(row)
        self.assertEqual(len(groups), 24)
        self.assertEqual(len(self.rows), 576)
        self.assertEqual(sum(r["predictions"] for r in self.rows), 172032)
        for model in self.web["models"]:
            key = model["repo"]
            base = groups[key, "Q4_K_M", "f16"]
            paired = {(r["window"], r["prefix_from"]): r for r in base}
            self.assertEqual(
                set(paired), set(itertools.product(range(8), [1024, 2048, 4096]))
            )
            for profile in model["profiles"].values():
                rows = groups[key, profile["quant"], profile["kv"]]
                self.assertEqual(
                    {r["loaded_buffer_bytes"] for r in rows}, {profile["bytes"]}
                )
                self.assertEqual(
                    profile["saved"], base[0]["loaded_buffer_bytes"] - profile["bytes"]
                )
                self.check_stats(rows, paired, profile["all"])
                for window, part in enumerate(profile["windows"]):
                    self.check_stats(
                        [r for r in rows if r["window"] == window], paired, part
                    )
                for start, part in zip(
                    [1024, 2048, 4096], profile["bands"], strict=True
                ):
                    band = sorted(
                        (r for r in rows if r["prefix_from"] == start),
                        key=lambda r: r["window"],
                    )
                    self.check_stats(band, paired, part)
                    self.assertEqual(
                        part["window_kl"],
                        [r["sum_kl_nats"] / r["predictions"] for r in band],
                    )

    def check_stats(self, rows, paired, stats):
        n = sum(r["predictions"] for r in rows)
        self.assertEqual(stats["n"], n)
        self.assertEqual(stats["correct"], sum(r["top1_correct"] for r in rows))
        self.assertEqual(stats["changed"], sum(r["top1_changes"] for r in rows))
        self.assertAlmostEqual(stats["kl"], sum(r["sum_kl_nats"] for r in rows) / n, 12)
        self.assertAlmostEqual(
            stats["nll"], sum(r["sum_nll_nats"] for r in rows) / n, 12
        )
        diffs = []
        for r in rows:
            ref = paired[r["window"], r["prefix_from"]]
            self.assertEqual(r["input_sha256"], ref["input_sha256"])
            diffs.append(r["sum_nll_nats"] - ref["sum_nll_nats"])
        delta = sum(diffs) / n
        self.assertAlmostEqual(stats["nll_delta"], delta, 12)
        self.assertAlmostEqual(stats["ppl_ratio"], math.exp(delta), 12)
