"""Check that the public difference tables imply the six published choices."""

import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/cache_study"))
import batch_results as br


class TestBatching(unittest.TestCase):
    def setUp(self):
        self.base, self.new = br.read_reports()

    def test_overlap(self):
        data, rows = br.rows_for(self.base, self.new)
        self.assertEqual(len(data["changed"]), 230)
        self.assertEqual(
            [x["row_id"] for x in rows if x["q4_vs_f16"] == "opposite"],
            self.new["overall"]["within_layouts"][0]["overlap"]["opposite"],
        )
        self.assertEqual(sum(r["changed_any"] for r in rows), 230)
        for row in rows:
            self.assertTrue(
                all(
                    (row[name] is not None) == row["changed_any"] for name in br.COLUMNS
                )
            )

    def test_inconsistent_edges_fail(self):
        group = copy.deepcopy(self.new["overall"])
        # Preserve the totals but attach the gain to a different question.
        row = group["across_layouts"][0]
        self.assertNotIn(0, row["gained"] + row["lost"])
        row["gained"][0] = 0
        with self.assertRaisesRegex(ValueError, "Impossible combination"):
            br.reconstruct(self.base["overall"], group, range(1267))

    def test_missing_overlap_is_rejected(self):
        self.new["groups"][0]["within_layouts"][0]["overlap"]["opposite"].remove(6)
        with self.assertRaisesRegex(ValueError, "Overlap"):
            br.rows_for(self.base, self.new)


if __name__ == "__main__":
    unittest.main()
