"""Protect the read-only local conversion path. No downloads or weights needed."""

import argparse
import contextlib
import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import model


class LocalFiles(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.output = self.root / "output"
        work = patch.object(model, "WORK", self.output)
        work.start()
        self.addCleanup(work.stop)
        net = patch.object(model.requests, "get", side_effect=AssertionError("network"))
        net.start()
        self.addCleanup(net.stop)

    def test_conflicting_options_and_overlapping_output(self):
        parser = argparse.ArgumentParser()
        for folder, download, stream in [
            (self.root, False, False),
            (self.source, True, False),
            (self.source, False, True),
            (self.source / "missing", False, False),
        ]:
            args = argparse.Namespace(source_dir=folder, download=download, stream=stream)
            with self.subTest(args=args), self.assertRaises(SystemExit) as exc:
                with contextlib.redirect_stderr(io.StringIO()):
                    model.source_directory(parser, args)
            self.assertEqual(exc.exception.code, 2)
        self.assertFalse(self.output.exists())

    def test_external_links_are_read_and_checked_in_place(self):
        blob = self.root / "blob"
        blob.write_bytes(b"fixture")
        digest = hashlib.sha256(blob.read_bytes()).hexdigest()
        layer = self.source / "layer-00.st"
        layer.symlink_to(blob)
        self.assertEqual(model.fetch(layer.name, digest, False, self.source), layer)
        with self.assertRaises(ValueError):
            model.fetch(layer.name, digest, True, self.source)
        with self.assertRaises(ValueError):
            model.fetch("../blob", digest, False, self.source)
        with self.assertRaises(FileNotFoundError):
            model.fetch("layer-01.st", digest, False, self.source)
        self.assertTrue(layer.is_symlink())
        self.assertEqual(blob.read_bytes(), b"fixture")
        self.assertFalse(self.output.exists())
        blob.write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "checksum"):
            model.fetch(layer.name, digest, False, self.source)

    def test_reject_unknown_checksum_list_before_consuming_shards(self):
        license_file = self.source / "LICENSE-NAL.txt"
        license_file.write_bytes(b"test license")
        manifest = self.source / "SHA256SUMS"
        with patch.object(model, "NAL", model.sha(license_file)):
            for contents in (b"", b"bad\n", b"x" * 100000):
                manifest.write_bytes(contents)
                with self.assertRaisesRegex(ValueError, "Unknown SHA256SUMS"):
                    model.inputs(False, self.source)
                self.assertEqual(manifest.read_bytes(), contents)
        self.assertEqual(list(self.output.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
