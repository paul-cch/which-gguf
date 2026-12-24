"""Compare byte-packed projections with the existing repack for difficult row boundaries."""

import unittest

import numpy as np
from puli_cpu._kernels import Linear


class TestCompact(unittest.TestCase):
    def test_every_trit_offset_and_the_longest_row(self):
        r = np.random.default_rng(35821)
        for k in (512, 1536, 4096, 6656, 19968):
            with self.subTest(width=k):
                m = 11
                inp = r.normal(size=(8, k)).astype("f")
                q = r.integers(0, 243, size=(m * k + 4) // 5, dtype="u1")
                s = r.integers(80, 175, size=(m, k // 128), dtype="u1")
                g = r.integers(0, 256, size=(m, k // 64), dtype="u1")
                ref = r.random((m, 1), dtype=np.float32)
                diag = r.normal(size=k).astype("f")
                expected = Linear.ternary(q, s, g, ref, diag)
                streamed = Linear.compact(q, s, g, ref, diag)
                self.assertLess(streamed.nbytes, expected.nbytes)
                for precise in (False, True):
                    for threads in (1, 2):
                        np.testing.assert_array_equal(
                            streamed.evaluate(inp, threads, precise),
                            expected.evaluate(inp, threads, precise),
                        )
                with self.assertRaises(ValueError):
                    streamed.arrays()
                with self.assertRaises(ValueError):
                    Linear.compact(q[:-1], s, g, ref, diag)
                with self.assertRaises(ValueError):
                    Linear.compact(q, s[1:], g, ref, diag)
                with self.assertRaises(ValueError):
                    Linear.compact(q, s, g[:3], ref, diag)
                q[-1] = 255
                with self.assertRaises(ValueError):
                    Linear.compact(q, s, g, ref, diag)
