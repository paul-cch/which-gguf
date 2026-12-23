"""Small dense references exercise packing boundaries and each quantization mode."""

import unittest

import numpy as np
from puli_cpu._kernels import Linear, hadamard


def transform(x):
    h = np.ones((1, 1))
    for _ in range(9):
        h = np.block([[h, h], [h, -h]])
    return (x.reshape(-1, 512) @ h / np.sqrt(512)).reshape(x.shape)


class KernelTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(20261223)
        self.m, self.k = 37, 1536
        self.diag = self.rng.normal(size=self.k).astype("f")
        self.x = self.rng.normal(size=(7, self.k)).astype("f")
        self.x[0] = 0

    def compare(self, layer, dense):
        reference = transform(self.x * self.diag) @ dense.T
        simple = layer.evaluate(self.x, 1, False)
        precise = layer.evaluate(self.x, 2, True)
        np.testing.assert_array_equal(simple, layer.evaluate(self.x, 2, False))
        norm = np.linalg.norm(reference)
        self.assertLess(np.linalg.norm(simple - reference) / norm, 0.012)
        self.assertLess(np.linalg.norm(precise - reference) / norm, 0.00006)
        np.testing.assert_array_equal(simple[0], np.zeros(self.m))
        self.assertLess(layer.nbytes, dense.nbytes // 2)

    def test_base3_and_per_group_multipliers(self):
        r, m, k = self.rng, self.m, self.k
        weights = r.integers(-1, 2, size=(m, k), dtype=np.int16)
        levels = np.pad(weights.ravel() + 1, (0, -weights.size % 5)).reshape(-1, 5)
        packed = (levels @ (3 ** np.arange(5))).astype("u1")
        s = r.integers(80, 175, size=(m, k // 128), dtype="u1")
        g = r.integers(0, 4, size=(m, k // 16), dtype="u1")
        gains = np.array([0.62, 0.86, 1.12, 1.48])[g]
        gain_codes = (g.reshape(m, -1, 4) @ (4 ** np.arange(4))).astype("u1")
        ref = r.random((m, 1), dtype=np.float32)
        scale = np.exp2((s.astype(float) - 128) / 24) * ref
        matrix = weights * gains.repeat(16, axis=1) * scale.repeat(128, axis=1)
        self.compare(Linear.ternary(packed, s, gain_codes, ref, self.diag), matrix)
        packed[-1] = 243
        with self.assertRaises(ValueError):
            Linear.ternary(packed, s, gain_codes, ref, self.diag)

    def test_int4_and_int8(self):
        r, m, k = self.rng, self.m, self.k
        s = r.random((m, k // 64), dtype=np.float32)
        for bits in (4, 8):
            if bits == 4:
                vals = r.integers(0, 16, size=(m, k), dtype="u1")
                codes = vals[:, 0::2] | (vals[:, 1::2] << 4)
                dense = vals.astype(float) - 7.5
            else:
                codes = r.integers(-128, 128, size=(m, k), dtype="i1")
                codes[0] = -128
                dense = codes.astype(float)
            self.compare(
                Linear.quantized(codes, s, self.diag), dense * s.repeat(64, axis=1)
            )

    def test_invalid_layout(self):
        s = np.ones((self.m, self.k // 64), dtype="f")
        q = np.zeros((self.m, self.k), dtype="i1")
        with self.assertRaises(ValueError):
            Linear.quantized(q[:, ::2], s, self.diag)
        with self.assertRaises(ValueError):
            Linear.quantized(q, s, self.diag[:-1])
        layer = Linear.quantized(q, s, self.diag)
        for x, threads in (
            (self.x, 0),
            (self.x, 129),
            (self.x[:0], 1),
            (np.full_like(self.x, np.nan), 1),
        ):
            with self.assertRaises(ValueError):
                layer.evaluate(x, threads, False)

    def test_embed_transform(self):
        x = self.rng.normal(size=(2, 6656)).astype("f")
        np.testing.assert_allclose(hadamard(x), transform(x), rtol=1e-5, atol=1e-6)
