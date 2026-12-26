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

    def test_mixed_direction_and_unknown_answers(self):
        item = next(e for e in choices.samples() if e["id"] == "mixed-qwen25-05-q3")
        rows = list(choices.file_rows(item))
        edge = "q4k_q8v_vs_q8k_q4v"
        self.assertEqual(sum(r[edge] == "gained" for r in rows), 221)
        self.assertEqual(sum(r[edge] == "lost" for r in rows), 289)
        for row in rows:
            self.assertEqual(row["q4k_q8v_mib"], 9.75)
            self.assertEqual(row["q8k_q4v_mib"], 9.75)
            self.assertEqual(row["cohort"], "small")
            self.assertEqual(row["threads"], 2)
            self.assertEqual(row["weight_hashes"], item["report"]["model_sha256"])
            self.assertEqual(row["serial_f16_vs_batch"] is None, row["row_id"] >= 24)
            if row[edge] == "lost":
                self.assertIs(row["q8k_q4v_correct"], True)
                self.assertIs(row["q4k_q8v_correct"], False)
            if not row["changed_any"]:
                self.assertIsNone(row["f16_correct"])

    def test_repeated_f16_check(self):
        trial = {"items": 24, "correct": 12, "changed": 2, "lost": [2], "gained": [3]}
        report = {"serial_f16": trial}
        patterns = dict.fromkeys(range(24))
        self.assertEqual(
            choices.serial_control(report, patterns), {2: "lost", 3: "gained"}
        )
        patterns[2] = (0, 1, 0)
        with self.assertRaisesRegex(ValueError, "Conflicting F16 verdict"):
            choices.serial_control(report, patterns)
        trial["lost"] = [24]
        with self.assertRaisesRegex(ValueError, "control rows"):
            choices.serial_control(report, patterns)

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
