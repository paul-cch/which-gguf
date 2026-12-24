"""Analytic fixtures for loss weighting and paired-input validation."""

import hashlib
import math
import unittest

from paired_scores import LABELS, aggregate, read_windows


def sample():
    rows = []
    for i in range(16):
        for label in LABELS:
            base = label == "q2_k"
            rows.append(
                {
                    "variant": label,
                    "window": i,
                    "start": 512 * i,
                    "input_sha256": hashlib.sha256(bytes([i])).hexdigest(),
                    "predictions": 256,
                    "sum_kl_nats": 256 * (0.2 if base else 0.3),
                    "sum_nll_nats": 256 * math.log(4 if base else 2 if i < 8 else 8),
                    "top1_changes": 3,
                    "top1_correct": 1 if base else 3,
                }
            )
    return rows


class ResultsTest(unittest.TestCase):
    def test_paired_loss_not_average_perplexity(self):
        rows = sample()[::-1]
        scores = aggregate(read_windows(rows, 8192))
        self.assertAlmostEqual(scores["perplexity_ratio_iq2_over_q2"], 1)
        self.assertEqual(scores["top1_changes"], 48)
        self.assertEqual(scores["predictions_per_model"], 4096)
        for label in LABELS:
            model = scores["models"][label]
            self.assertAlmostEqual(model["perplexity"], 4)
            self.assertEqual(model["lower_loss_windows"], 8)
        trial = scores["models"]["iq2_mix"]
        self.assertEqual(trial["kl_from"], "q2_k")
        self.assertAlmostEqual(trial["mean_kl_nats"], 0.3)
        self.assertEqual(trial["top1_correct"], 48)

    def test_no_missing_or_damaged_windows(self):
        for field, value in (
            ("input_sha256", "0" * 64),
            ("start", 512),
            ("variant", "q2_k"),
            ("sum_kl_nats", "nan"),
            ("top1_changes", 9),
            ("top1_correct", 10),
        ):
            with self.subTest(field=field):
                rows = sample()
                rows[1][field] = value
                with self.assertRaises(ValueError):
                    read_windows(rows, 8192)
        with self.assertRaises(ValueError):
            read_windows(sample()[:-1], 8192)


if __name__ == "__main__":
    unittest.main()
