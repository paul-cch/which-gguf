"""Protect target alignment, loss ratios, log checks and the matched-position counts."""

import math
import tempfile
import unittest
from pathlib import Path

from tools.cache_study import matched as m


class MatchedTest(unittest.TestCase):
    def test_positions_and_corrupt_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder) / "records.tsv"
            content = "passage\tposition\ttarget\tpredicted\tnll\n"
            content += "".join(
                f"{p}\t{position}\t7\t5\t0.5\n"
                for p in range(1, 5)
                for position in range(16384 * p - 1023, 16384 * p)
            )
            f.write_text(content)
            rows = m.parse_predictions(f, 8)
            self.assertEqual(len(rows), 4092)
            self.assertEqual(m.ppl(rows), math.exp(0.5))
            for bad in [
                content.replace("15361", "15362", 1),
                content.replace("0.5", "nan", 1),
                content.replace("\t7\t", "\t8\t", 1),
                content[:-60],
                content + "\n",
            ]:
                f.write_text(bad)
                with self.assertRaises(ValueError):
                    m.parse_predictions(f, 8)

    def test_relative_swap_and_target_guard(self):
        grid = {}
        for model, n, k, v in m.TESTS:
            p = {
                ("q8_0", 2048): 2,
                ("q8_0", 16384): 3,
                ("q4_0", 2048): 4,
                ("q4_0", 16384): 3,
            }.get((k, n), 1.5)
            grid[model, n, k, v] = [
                (i % 10, i % 10 if k == "f16" else 0, math.log(p)) for i in range(4092)
            ]
        summary = m.summarize(grid)
        self.assertEqual(len(summary["settings"]), 12)
        self.assertEqual(len(summary["swaps"]), 10)
        for row in summary["swaps"]:
            self.assertAlmostEqual(row["ratio"], 2)
        for row in summary["settings"]:
            self.assertEqual(row["changed"], 0 if row["key_type"] == "f16" else 3682)
            self.assertEqual(row["gained"], 0)
            self.assertEqual(row["lost"], row["changed"])
        grid[m.TESTS[-1]][0] = (1, 2, 0.5)
        with self.assertRaisesRegex(ValueError, "Target tokens differ"):
            m.summarize(grid)

    def test_read_runtime(self):
        fields = "\n".join(
            f"llama_context: {name} = {value}"
            for name, value in [
                ("n_ctx", 16384),
                ("n_seq_max", 1),
                ("n_batch", 512),
                ("n_ubatch", 128),
                ("flash_attn", "enabled"),
            ]
        )
        log = (
            fields
            + "\nprint_info: n_vocab = 65536\nCPU KV buffer size = 10.00 MiB\nllama_kv_cache: size = 10.00 MiB (sample), K (q8_0): 6.00 MiB, V (q4_0): 4.00 MiB"
        )
        self.assertEqual(
            m.validate_log(log, 16384, "q8_0", "q4_0"),
            (65536, {"KV": [10.0], "rotation": [], "RS": []}),
        )
        for invalid in [
            log.replace("6.00 MiB", "5.00 MiB"),
            log.replace("q8_0", "q4_0"),
            log.replace("enabled", "disabled"),
            log + "\nCPU_REPACK model buffer",
        ]:
            with self.assertRaises(ValueError):
                m.validate_log(invalid, 16384, "q8_0", "q4_0")
