"""Small closed-form tests for the Pack of Pups comparison."""

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import evaluate as e
import numpy as np
from quality import COUNT, window_scores


class EvaluationTest(unittest.TestCase):
    def test_strict_check_and_tool_selection(self):
        for kind, _, target in e.PROBES:
            with self.subTest(case=kind):
                if kind in e.TOOLS:
                    fn = {
                        "name": e.TOOLS[kind]["function"]["name"],
                        "arguments": json.dumps(target),
                    }
                    call = {"type": "function", "function": fn}
                    self.assertTrue(e.match(kind, {"tool_calls": [call]}, target))
                    self.assertFalse(
                        e.match(kind, {"tool_calls": [call, call]}, target)
                    )
                    fn["arguments"] = "invalid"
                    self.assertFalse(e.match(kind, {"tool_calls": [call]}, target))
                    fn["arguments"] = json.dumps(target)
                    fn["name"] = "other"
                    self.assertFalse(e.match(kind, {"tool_calls": [call]}, target))
                else:
                    value = target if isinstance(target, str) else json.dumps(target)
                    self.assertTrue(
                        e.match(kind, {"content": " " + value + "\n"}, target)
                    )
                    self.assertFalse(e.match(kind, {"content": value + "."}, target))
                    self.assertFalse(
                        e.match(kind, {"tool_calls": [{}], "content": value}, target)
                    )

    def test_probability_direction_and_matched_tokens(self):
        # The reference predicts zero at p=3/4. The trial predicts one at 2/3.
        # Every scored token in this fixture is zero.
        def sample(path, values):
            with path.open("wb") as stream:
                for _ in range(e.WINDOWS):
                    np.zeros(e.LENGTH, "<i4").tofile(stream)
                    np.tile(np.log(values).astype("<f4"), (COUNT, 1)).tofile(stream)
            return path, {"tokens": e.WINDOWS * e.LENGTH}

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            a = sample(d / "a", [3, 1])
            b = sample(d / "b", [1, 2])
            with patch.object(
                e, "window_scores", lambda x, y, t: window_scores(x, y, t, vocab=2)
            ):
                rows = e.compare(a, b)
                self.assertEqual(len(rows), 32)
                for i, row in enumerate(rows):
                    self.assertEqual(row["variant"], e.LABELS[i % 2])
                    self.assertEqual(row["top1_correct"], 0 if i % 2 else COUNT)
                    self.assertEqual(row["top1_changes"], COUNT)
                    self.assertAlmostEqual(
                        row["sum_nll_nats"] / COUNT, math.log(3 if i % 2 else 4 / 3)
                    )
                    p, q = (0.75, 1 / 3) if i % 2 else (1 / 3, 0.75)
                    kl = p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))
                    self.assertAlmostEqual(row["sum_kl_nats"] / COUNT, kl)
                with b[0].open("r+b") as f:
                    f.write(bytes([1]))
                with self.assertRaisesRegex(ValueError, "Unpaired text"):
                    e.compare(a, b)


if __name__ == "__main__":
    unittest.main()
