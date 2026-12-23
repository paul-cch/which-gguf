"""Check IQ4_NL filtering across arbitrary transfer boundaries and damaged inputs."""

import hashlib
import io
import unittest

import numpy as np
from collect_iq import HEADER, WIDTH, extract


class TestCollector(unittest.TestCase):
    def setUp(self):
        self.rows = 31
        self.raw = np.random.default_rng(42).bytes(HEADER + self.rows * WIDTH)
        self.ids = np.array([0, 7, 9, 10, 11, 12, 30], dtype="<u4")

    def read(self, buf, stride):
        f = io.BytesIO()
        extract(
            (buf[i : i + stride] for i in range(0, len(buf), stride)),
            self.ids,
            f,
            rows=self.rows,
            header_sha=hashlib.sha256(self.raw[:HEADER]).hexdigest(),
            source_sha=hashlib.sha256(self.raw).hexdigest(),
        )
        return f.getvalue()

    def test_orders_first_and_last(self):
        wanted = self.raw[:HEADER] + b"".join(
            self.raw[HEADER + i * WIDTH : HEADER + (i + 1) * WIDTH]
            for i in map(int, self.ids)
        )
        for size in (1, 142, 144, 145, 192, 336, 433, 2000, len(self.raw)):
            with self.subTest(size=size):
                self.assertEqual(self.read(self.raw, size), wanted)

    def test_missing_extra_or_corrupt(self):
        for i in (0, HEADER + 2, HEADER + WIDTH + 1, len(self.raw) - 1):
            damaged = bytearray(self.raw)
            damaged[i] ^= 7
            with self.assertRaises(ValueError):
                self.read(damaged, 317)
        for data in (
            b"",
            self.raw[:-WIDTH],
            self.raw[:-1],
            self.raw + b"x",
            self.raw + b"x" * WIDTH,
        ):
            with self.assertRaises(ValueError):
                self.read(data, 459)

    def test_changed_ids(self):
        for bad in ([2, 1], [1, 1], [0, 31], [], [-1, 0]):
            self.ids = np.array(bad, dtype=np.int64)
            with self.assertRaises(ValueError):
                self.read(self.raw, 9)


if __name__ == "__main__":
    unittest.main()
