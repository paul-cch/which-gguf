"""Small independent checks on error aggregation, repeated rows and BF16 decoding."""

import unittest

import numpy as np
from audit import add_errors
from project import accumulate, score


class PairedTests(unittest.TestCase):
    def test_tiled_matches_direct(self):
        rng = np.random.default_rng(92)
        x = rng.integers(-10, 11, (3, 5, 16)).astype("<f4")
        # Make one reference vector and a separate candidate vector exactly zero.
        x[0, 0] = 0
        x[1, 1] = 0
        w = rng.integers(-16, 17, (19, 16)).astype("<f4") / 8
        bf = (w.view("<u4") >> 16).astype("<u2")
        out = accumulate(x, bf, tile=7)
        expected = x.astype(np.float64) @ w.T
        for i in range(2):
            ref, other = expected[0], expected[i + 1]
            direct = []
            for a, b in zip(ref, other):
                den = np.linalg.norm(a) * np.linalg.norm(b)
                if den > 0:
                    direct.append(a @ b / den)
            report = score(out[i])
            self.assertEqual(report["excluded_cosines"], 2 - i)
            self.assertAlmostEqual(report["median_cosine"], np.median(direct))
            self.assertAlmostEqual(
                report["relative_rmse"],
                np.linalg.norm(other - ref) / np.linalg.norm(ref),
            )

    def test_repeated_rows(self):
        x = np.arange(768, dtype=np.float32).reshape(6, 128)
        y = x.copy()
        y[0, 0] = 10
        z = x + 1
        counts = np.asarray([4, 1, 2])
        result = {
            k: {"norm": 0, "stock": 0, "ptq": 0} for k in ("distinct", "with_repeats")
        }
        add_errors(result, x, y, z, counts)
        self.assertEqual(result["distinct"]["ptq"], 100)
        self.assertEqual(result["with_repeats"]["ptq"], 400)
        self.assertEqual(result["with_repeats"]["stock"], 7 * 256)
        ref = np.repeat(x.astype(np.float64).reshape(-1, 256), counts, axis=0)
        self.assertEqual(result["with_repeats"]["norm"], np.sum(ref * ref))


if __name__ == "__main__":
    unittest.main()
