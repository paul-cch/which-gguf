"""Exercise interrupted conversions using tiny local arrays and no model weights."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import dense
import numpy as np


class Resume(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "output"
        self.original = Path(__file__).resolve().parents[2] / "data/neutrino-2"
        self.plan = [
            dense.Tensor("first", (4, 32), dense.Q.Q5_0, ("test", 1)),
            dense.Tensor("second", (6, 32), dense.Q.Q8_0, ("test", 2)),
            dense.Tensor("last", (4, 32), dense.Q.F32, ("test", 3)),
        ]
        self.prefix = bytes(range(64))
        self.size = len(self.prefix) + sum(t.padded for t in self.plan)
        self.part = self.out / (dense.NAME + ".part")
        self.final = self.out / dense.NAME
        self.journal = self.out / "progress.jsonl"

    def convert(self, resume=False, interrupt=False):
        args = SimpleNamespace(
            resume=resume, output=self.out, keep_free=0, original=self.original
        )
        ref = SimpleNamespace(codebook=lambda *args: None)

        def matrices(_, w, books, tensor):
            x = np.random.default_rng(tensor.source[1]).standard_normal(
                tensor.shape, dtype=np.float32
            )
            if interrupt and tensor.name == "second":
                yield x
                raise InterruptedError
            yield x

        with patch.object(dense, "chunks", matrices), redirect_stdout(StringIO()):
            dense.output(ref, None, args, self.prefix, self.plan, self.size)

    def interrupted(self):
        with self.assertRaises(InterruptedError):
            self.convert(interrupt=True)
        self.assertFalse(self.final.exists())
        self.assertTrue(self.part.exists())
        self.assertEqual(len(self.journal.read_text().splitlines()), 1)

    def test_resume_rewrites_only_the_uncommitted_tail(self):
        self.interrupted()
        first = self.journal.read_bytes()
        with self.part.open("r+b") as f:
            f.seek(len(self.prefix) + self.plan[0].padded)
            f.write(b"bad")
        self.convert(resume=True)
        report = json.loads((self.out / "conversion.json").read_bytes())
        self.assertTrue(self.journal.read_bytes().startswith(first))
        self.assertEqual(
            report["sha256"], hashlib.sha256(self.final.read_bytes()).hexdigest()
        )
        self.assertEqual(self.final.stat().st_nlink, 1)
        self.assertFalse(self.part.exists())
        self.assertEqual(report["size"], self.size)
        with self.assertRaisesRegex(ValueError, "fresh output"):
            self.convert(resume=True)
        self.out = self.root / "clean"
        self.convert()
        self.assertEqual(self.final.read_bytes(), (self.out / dense.NAME).read_bytes())

    def test_corrupted_completed_tensor_stops_before_writing(self):
        self.interrupted()
        data = bytearray(self.part.read_bytes())
        data[len(self.prefix)] ^= 1
        self.part.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.convert(resume=True)
        self.assertEqual(data, self.part.read_bytes())
        self.assertFalse(self.final.exists())

    def test_changed_license_and_linked_part_are_rejected(self):
        self.interrupted()
        name = "NOTICE"
        (self.out / name).write_text("different")
        with self.assertRaisesRegex(ValueError, "changed NOTICE"):
            self.convert(resume=True)
        (self.out / name).write_bytes((self.original / name).read_bytes())
        (self.root / "copy").hardlink_to(self.part)
        with self.assertRaisesRegex(ValueError, "invalid checkpoint"):
            self.convert(resume=True)

    def test_insufficient_space_keeps_existing_bytes(self):
        self.interrupted()
        before = self.part.read_bytes()
        with (
            patch.object(
                dense.shutil, "disk_usage", return_value=SimpleNamespace(free=0)
            ),
            self.assertRaisesRegex(ValueError, "insufficient free disk"),
        ):
            self.convert(resume=True)
        self.assertFalse(self.final.exists())
        self.assertEqual(before, self.part.read_bytes())


if __name__ == "__main__":
    unittest.main()
