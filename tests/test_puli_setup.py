"""Small transfer fixtures. No network, runtime binaries or weights required."""

from __future__ import annotations

import hashlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.puli.ternary import setup_puli as setup


class Reply(io.BytesIO):
    def __init__(self, body, status, headers):
        super().__init__(body)
        self.status = status
        self.headers = headers

    def geturl(self):
        return "https://example.org/model"


class TransferTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.info = ("model", 6, hashlib.sha256(b"abcdef").hexdigest())
        self.dest = self.folder / "model"
        self.part = self.folder / "model.part"
        disk = patch.object(
            setup.shutil, "disk_usage", return_value=type("Disk", (), {"free": 3 << 30})
        )
        self.free = disk.start()
        self.addCleanup(disk.stop)
        net = patch.object(
            setup.urllib.request,
            "urlopen",
            side_effect=AssertionError("unexpected network"),
        )
        self.open = net.start()
        self.addCleanup(net.stop)

    def transfer(self, *args):
        if args:
            self.open.side_effect = [Reply(*args)]
        return setup.fetch(self.folder, "https://example.org", self.info)

    def test_interruption_then_resume(self):
        with self.assertRaisesRegex(ValueError, "closed early"):
            self.transfer(b"abc", 200, {})
        self.assertFalse(self.dest.exists())
        self.assertEqual(self.part.read_bytes(), b"abc")
        self.transfer(b"def", 206, {"Content-Range": "bytes 3-5/6"})
        self.assertEqual(self.open.call_args.args[0].get_header("Range"), "bytes=3-")
        self.assertFalse(self.part.exists())
        self.assertEqual(self.dest.read_bytes(), b"abcdef")
        self.assertEqual(self.dest, self.transfer())
        self.assertEqual(self.open.call_count, 2)

    def test_wrong_range(self):
        self.part.write_bytes(b"abc")
        with self.assertRaisesRegex(ValueError, "byte range"):
            self.transfer(b"def", 206, {"Content-Range": "bytes 0-2/6"})
        self.assertEqual(self.part.read_bytes(), b"abc")

    def test_hash_failure_never_promoted(self):
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.transfer(b"abCdef", 200, {})
        self.assertFalse(self.dest.exists())

    def test_no_overwrite(self):
        self.dest.write_bytes(b"wrong!")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.transfer()
        self.assertEqual(self.dest.read_bytes(), b"wrong!")
        self.open.assert_not_called()

    def test_low_disk_before_request(self):
        self.free.return_value.free = 0
        with self.assertRaisesRegex(ValueError, "disk space"):
            self.transfer()
        self.open.assert_not_called()

    def test_refuse_linked_partial(self):
        unrelated = self.folder / "original"
        unrelated.write_bytes(b"ab")
        os.link(unrelated, self.part)
        with self.assertRaisesRegex(ValueError, "ownership"):
            self.transfer()
        self.assertEqual(unrelated.read_bytes(), b"ab")
        self.open.assert_not_called()

    def test_verified_local_symlink(self):
        target = self.folder / "cached"
        target.write_bytes(b"abcdef")
        self.dest.symlink_to(target)
        self.assertEqual(self.transfer().resolve(), target)
        self.open.assert_not_called()
