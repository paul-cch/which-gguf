"""Both layouts must generate the same activations, including after closing files."""

import gc
import tempfile
import unittest
from pathlib import Path

import numpy as np
from puli_cpu._kernels import Linear
from puli_cpu.mapped import read_tensors, restore
from puli_cpu.repack import add, save_group
from safetensors import SafetensorError


class TestFiles(unittest.TestCase):
    def test_roundtrip(self):
        r = np.random.default_rng(7462)
        m, k = 13, 1536
        diag = r.standard_normal(k, dtype="f")
        factors = r.integers(30, 178, size=(m, k // 128), dtype="u1")
        gains = r.integers(256, size=(m, k // 64), dtype="u1")
        packed = r.integers(243, size=((m * k + 4) // 5,), dtype="u1")
        row = r.random((m, 1), dtype="f")
        scale = r.random((m, k // 64), dtype="f")
        data = r.integers(256, size=(m, k // 2), dtype="u1")
        wide = r.integers(-128, 128, size=(m, k), dtype="i1")
        layer = {
            "t": Linear.ternary(packed, factors, gains, row, diag),
            "u": Linear.quantized(data, scale, diag),
            "v": Linear.quantized(wide, scale, diag),
        }
        x = r.normal(size=(4, k)).astype("f")
        arrays = {}
        for name, obj in layer.items():
            add(arrays, name, obj)
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "weights.safetensors"
            save_group(file, arrays)
            views = read_tensors(file)
            self.assertTrue(all(not v.flags.writeable for v in views.values()))
            loaded = {key: restore(views, key) for key in layer}
            with self.assertRaises((ValueError, TypeError)):
                Linear.mapped(views["t.q"], views["t.f"][:3], row, diag)
            broken = Path(d) / "broken.safetensors"
            broken.write_bytes(file.read_bytes()[:-512])
            with self.assertRaises((ValueError, SafetensorError)):
                read_tensors(broken)
            del views
        gc.collect()
        for key, matrix in loaded.items():
            self.assertEqual(matrix.nbytes, layer[key].nbytes)
            for precise in (True, False):
                a = matrix.evaluate(x, 2, precise)
                b = layer[key].evaluate(x, 2, precise)
                np.testing.assert_array_equal(a, b)
