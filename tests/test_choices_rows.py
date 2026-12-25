"""Check the small GGUF table against the paired counts and a corrupted pairing."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/cache_study"))
import choices_rows as choices


class ChoiceRows(unittest.TestCase):
    def setUp(self):
        self.example = next(e for e in choices.samples() if e["id"] == "qwen3-06-q4")

    def test_incomplete_labels(self):
        rows = list(choices.file_rows(self.example))
        self.assertEqual(len(rows), 1267)
        self.assertEqual(sum(r["q4_vs_f16"] == "lost" for r in rows), 301)
        self.assertEqual(sum(r["q4_vs_f16"] == "gained" for r in rows), 245)
        for row in rows:
            self.assertEqual(row["group_id"], row["row_id"] % 6)
            for key in choices.KEYS:
                self.assertEqual(row[key + "_correct"] is not None, row["changed_any"])
            if row["q4_vs_f16"] == "same":
                self.assertEqual(row["q4_0_correct"], row["f16_correct"])

    def test_swapping_one_gain_for_an_unchanged_row(self):
        results = self.example["report"]["overall"]
        changed = {
            i for entry in results for key in ("gained", "lost") for i in entry[key]
        }
        results[1]["gained"][0] = min(set(range(1267)) - changed)
        with self.assertRaisesRegex(ValueError, "directions"):
            list(choices.file_rows(self.example))

    def test_unavailable_group(self):
        self.example["report"]["blocks"].pop()
        with self.assertRaisesRegex(ValueError, "six complete"):
            list(choices.file_rows(self.example))


if __name__ == "__main__":
    unittest.main()
