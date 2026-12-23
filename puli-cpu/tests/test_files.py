import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from puli_cpu import files


class TestDownloads(unittest.TestCase):
    def test_scoped_uncredentialed_download(self):
        for mapped in (True, False):
            with (
                tempfile.TemporaryDirectory() as td,
                patch("huggingface_hub.snapshot_download") as fetch,
            ):
                path = Path(td)
                files.download(path, mapped=mapped)
                self.assertEqual(
                    fetch.call_args.args[0], files.MAPPED_REPO if mapped else files.REPO
                )
                request = fetch.call_args.kwargs
                self.assertEqual(
                    request["revision"], files.MAPPED_REV if mapped else files.REV
                )
                self.assertRegex(request["revision"], r"^[0-9a-f]{40}$")
                self.assertIs(request["token"], False)
                self.assertEqual(request["local_dir"], path)
                allow = request["allow_patterns"]
                self.assertEqual(len(set(allow)), 25 if mapped else 64)
                self.assertTrue(
                    {
                        "LICENSE",
                        "LICENSE-NAL.txt",
                        "USAGE_POLICY.md",
                        "SHA256SUMS",
                    }.issubset(allow)
                )
                self.assertFalse(
                    any(c in name for name in allow for c in ("*", "/", ".py"))
                )
                (path / "keep").write_text("unchanged")
                with self.assertRaises(ValueError):
                    files.download(path, mapped=mapped)
                fetch.assert_called_once()

    def test_bad_manifest_stops_before_loading_weights(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)
            (path / "LICENSE-NAL.txt").write_text("untrusted")
            with self.assertRaises(ValueError):
                files.check_files(path)
            with self.assertRaises(ValueError):
                files.check_files(path, mapped=True)
