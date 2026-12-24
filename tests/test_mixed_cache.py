"""Reproduce the mixed-cache comparisons and reject truncated or inconsistent logs."""

import hashlib
import json
import math
import unittest

import pyarrow.parquet as pq

from tools.cache_study import mixed_results as results
from tools.cache_study import plan_export as plans

ALLOC = """print_info: n_embd_k_gqa = 128
print_info: n_embd_v_gqa = 128
llama_kv_cache: CPU KV buffer size = 9.75 MiB
llama_kv_cache: size = 9.75 MiB (2048 cells, 24 layers, 1/1 seqs), K (q8_0): 6.38 MiB, V (q4_0): 3.38 MiB
llama_kv_cache: n_rot_k = 64, n_embd_head_k_all = 64
llama_kv_cache: n_rot_v = 64, n_embd_head_k_all = 64
"""
EVALUATOR = """n_threads = 2 (n_threads_batch = 2)
REPACK = 1
CPU_REPACK model buffer size
llama_context: n_seq_max = 1
llama_context: n_ctx = 2048
llama_context: n_batch = 512
llama_context: n_ubatch = 128
llama_context: flash_attn = enabled
calculating perplexity over 8 chunks, n_ctx=2048, batch_size=512, n_seq=1
[1]12.3382,[2]14.9858,[3]15.8735,[4]16.1307,[5]16.6136,[6]14.1960,[7]12.6520,[8]12.5293,
Final estimate: PPL = 12.5293 +/- 0.38616
prompt eval time =  295335.73 ms / 16384 tokens
"""


class ReadingTest(unittest.TestCase):
    def test_round_only_after_summing(self):
        sizes = results.shape(ALLOC, "q8_0", "q4_0")
        self.assertEqual(sizes["key_bytes"], 2048 * 24 * 128 // 32 * 34)
        self.assertEqual(sizes["value_bytes"], 2048 * 24 * 128 // 32 * 18)
        self.assertEqual(sizes["kv_bytes"], 9.75 * 2**20)
        for old, new in [
            ("9.75", "9.76"),
            ("24 layers", "23 layers"),
            ("V (q4_0)", "V (q8_0)"),
            ("n_rot_k = 64", "n_rot_k = 0"),
        ]:
            with self.subTest(field=old), self.assertRaises(ValueError):
                results.shape(ALLOC.replace(old, new), "q8_0", "q4_0")

    def test_truncation_or_fallback(self):
        self.assertEqual(results.readings(EVALUATOR)["ppl"], 12.5293)
        for old, new in [
            ("[8]12.5293,", ""),
            ("[2]", "[3]"),
            ("PPL = 12.5293", "PPL = 12.5294"),
            ("enabled", "disabled"),
            ("16384 tokens", "14336 tokens"),
        ]:
            with self.subTest(field=old), self.assertRaises(ValueError):
                results.readings(EVALUATOR.replace(old, new))

    def test_cumulative_rounding(self):
        actual = [10.33, 17.2, 31.52, 4.7, 13.95, 10.77, 12.37, 8.74]
        row = {"file_sha256": "a" * 64, "kv_bytes": 1024}
        for i, name in enumerate(results.READINGS, 1):
            row[name] = round(math.prod(actual[:i]) ** (1 / i), 4)
            lo, hi = results.chunk_interval(row, i)
            self.assertLessEqual(lo, actual[i - 1])
            self.assertGreaterEqual(hi, actual[i - 1])
        row["ppl"] = row[results.READINGS[-1]]
        self.assertEqual(results.paired(row, row)["unresolved"], len(actual))
        with self.assertRaises(ValueError):
            results.paired(row, row | {"kv_bytes": 2048})


class PublishedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.csv = results.DATA / "mixed-cache.csv"
        cls.rows = results.decode(cls.csv)
        cls.catalog = json.loads(plans.CATALOG.read_bytes())
        cls.extra = json.loads(plans.INDEX.read_bytes())

    def test_mixed_results(self):
        data = results.report(self.rows)
        self.assertEqual(len(self.rows), 54)
        self.assertEqual(sum(r["predictions"] for r in self.rows), 441936)
        script = (results.PAGE / "results.js").read_text()
        self.assertEqual(
            json.loads(script.removeprefix("window.KV_STUDY=").removesuffix(";\n")),
            json.loads(json.dumps(data)),
        )
        self.assertEqual(
            data["csv_sha256"], hashlib.sha256(self.csv.read_bytes()).hexdigest()
        )
        self.assertEqual(
            self.csv.read_bytes(), (results.PAGE / self.csv.name).read_bytes()
        )
        self.assertEqual(
            pq.read_table(results.DATA / "mixed_cache.parquet").to_pylist(), self.rows
        )
        for field in ("context_bytes", "predictions", "rotation_bytes", "key_bytes"):
            bad = [self.rows[0] | {field: self.rows[0][field] + 1}, *self.rows[1:]]
            with self.subTest(field=field), self.assertRaises(ValueError):
                results.report(bad)

    def test_all_measured_contexts_match_cpu_plans(self):
        index = plans.sources(self.catalog)
        for r in self.rows:
            _, b = index[r["repo_id"], r["revision"], r["quant"]]
            k, v = r["key_type"], r["value_type"]
            table, fmt = (self.catalog, k) if k == v else (self.extra, f"{k}:{v}")
            ctx, _ = table["profiles"][b["profile"]][fmt][str(r["context_tokens"])]
            self.assertEqual(ctx, r["context_bytes"])

    def test_exported_allocations(self):
        plans.validate(self.catalog, self.extra)
        plans.verify_loaded(self.catalog, self.extra)
        totals = plans.summary(self.catalog, self.extra)
        self.assertEqual(totals["plans"], 6 * totals["contexts"])
        expected = plans.plans(self.catalog, self.extra)
        file = pq.ParquetFile(plans.TABLE)
        self.assertEqual(file.metadata.num_rows, totals["plans"])
        for batch in file.iter_batches(batch_size=2048):
            self.assertEqual(
                batch.to_pylist(), [next(expected) for _ in range(batch.num_rows)]
            )
        self.assertIsNone(next(expected, None))


if __name__ == "__main__":
    unittest.main()
