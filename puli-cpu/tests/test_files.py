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

    def test_existing_cache_is_reused_and_releases_stay_separate(self):
        with (
            tempfile.TemporaryDirectory() as td,
            patch.dict("os.environ", XDG_CACHE_HOME=td),
        ):
            new = files.default_folder()
            old = new.with_name(files.LEGACY_REV[:12])
            self.assertEqual(new.name, files.REV[:12])
            old.mkdir(parents=True)
            (old / "SHA256SUMS").touch()
            self.assertEqual(files.default_folder(), old)
            self.assertNotEqual(files.default_folder(release="1.5"), old)
            new.mkdir()
            self.assertEqual(files.default_folder(), new)

    def test_release_detection_respects_explicit_selection(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)
            self.assertEqual(files.select_release(None), "1.0")
            self.assertEqual(files.select_release(path), "1.0")
            (path / "SHA256SUMS").touch()
            for digest in (files.PULI_15.manifest, files.MLX_MANIFEST):
                with patch.object(files, "read_manifest", return_value=(b"", digest)):
                    self.assertEqual(files.select_release(path), "1.5")
                    self.assertEqual(files.select_release(path, "1.0"), "1.0")

    def test_each_pinned_manifest_is_specific_to_its_release_and_layout(self):
        import hashlib

        layouts = [
            (files.MANIFEST, "1.0", False),
            (files.ORIGINAL_MANIFEST, "1.0", False),
            (files.PREPARED_MANIFEST, "1.0", False),
            (files.PULI_15.manifest, "1.5", False),
            (files.MLX_MANIFEST, "1.5", False),
            (files.MAPPED_MANIFEST, "1.0", True),
            (files.CORRECTED_MAPPED_MANIFEST, "1.0", True),
        ]
        for ver, mapped in (("1.0", False), ("1.5", False), ("1.0", True)):
            raw = b"".join(
                (hashlib.sha256(n.encode()).hexdigest() + "  " + n + "\n").encode()
                for n in files.required(mapped)
            )
            for digest, target, layout in layouts + [("0" * 64, None, None)]:
                with (
                    self.subTest(release=ver, mapped=mapped, digest=digest),
                    patch.object(files, "read_manifest", return_value=(raw, digest)),
                    patch.object(files, "verify") as verify,
                ):
                    if (target, layout) == (ver, mapped):
                        files.check_files(Path("."), mapped=mapped, release=ver)
                        self.assertEqual(
                            verify.call_count, len(files.required(mapped)) + 1
                        )
                    else:
                        with self.assertRaisesRegex(ValueError, "SHA256SUMS"):
                            files.check_files(Path("."), mapped=mapped, release=ver)
                        verify.assert_called_once_with(
                            Path("LICENSE-NAL.txt"), files.NAL
                        )
