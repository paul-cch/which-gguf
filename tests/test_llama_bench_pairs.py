"""Contract tests for the pinned benchmark dataset. No external files or network."""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.llama_bench.pairs.build import (
    COLUMNS,
    WEB,
    comparisons,
    csv_bytes,
    script,
    sources,
    verify,
)


def published():
    line = (WEB / "data.js").read_text(encoding="utf-8").splitlines()[1]
    return json.loads(line.removeprefix("const SpeedPairsData = ").removesuffix(";"))


class SpeedPairs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.page = published()
        cls.runs = [
            dict(zip(cls.page["fields"], row, strict=True)) for row in cls.page["runs"]
        ]
        cls.table = {r["run_id"]: r for r in cls.runs}

    def test_published_pairs(self):
        pairs = comparisons(self.runs)
        verify(self.runs, pairs)
        indexed = {r["pair_id"]: r for r in pairs}
        self.assertEqual(len(indexed), 1661)
        self.assertEqual(len(self.runs), 947)
        self.assertEqual(self.page["fields"], COLUMNS["measurements"])
        self.assertEqual(sum(r["high_spread"] for r in pairs), 30)
        record = indexed["k199.k200"]
        self.assertEqual(record["change"], "cpu_moe")
        self.assertEqual((record["a_setting"], record["b_setting"]), ("0", "12"))
        self.assertEqual(record["kv"], "Unreported")
        self.assertAlmostEqual(record["change_percent"], -46.0, places=1)
        self.assertIn("k107.k111", indexed)
        self.assertNotIn("k107.k113", indexed)

    def test_controls_and_missing_values(self):
        a = self.table["k199"]
        b = self.table["k200"]
        for field in self.page["controls"]:
            self.assertEqual(comparisons([a, {**b, field: "another value"}]), [])
        self.assertEqual(comparisons([a, {**b, "depth": 500}]), [])
        with self.assertRaises(ValueError):
            comparisons([a, a])
        with self.assertRaises(ValueError):
            comparisons([a, {**a, "run_id": "k999", "kv": "q8_0"}])
        with self.assertRaises(ValueError):
            comparisons([a, {**b, "filename": "other.gguf"}])

    def test_sources_and_exports(self):
        pins = sources()
        self.assertEqual(sum(len(x["files"]) for x in pins.values()), 111)
        self.assertEqual(sum(x["timings"] for x in self.runs), 114)
        self.assertEqual(
            sum(x["cpu_moe"] > 0 and x["source"] == "advisor" for x in self.runs),
            117,
        )
        for name, source in pins.items():
            entry = self.page["sources"][name]
            self.assertEqual(entry["source_url"], source["source"])
            for k in ("author", "title", "homepage", "license_url"):
                self.assertEqual(entry[k], source[k])
        rows = [dict(source=k, **v) for k, v in self.page["sources"].items()]
        self.assertEqual(
            script({"measurements": self.runs, "sources": rows}),
            (WEB / "data.js").read_bytes(),
        )
        with self.assertRaises(ValueError):
            csv_bytes([{"name": "=sum(A2:A3)"}])
        with self.assertRaisesRegex(ValueError, "local path"):
            unsafe = {**self.runs[0], "filename": "/sample/private.gguf"}
            script({"measurements": [unsafe], "sources": rows})
        with self.assertRaises(ValueError):
            script(
                {
                    "measurements": [{**self.runs[0], "model": "</script>"}],
                    "sources": rows,
                }
            )


if __name__ == "__main__":
    unittest.main()
