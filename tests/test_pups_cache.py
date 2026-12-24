"""Reproduce the cache symlink problem using tiny files, without PyTorch."""

import contextlib
import hashlib
import io
import shlex
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.pups import from_cache as cache


class SnapshotTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name).resolve()
        self.model = self.root / "models--LoyalAI--Pack-of-Pups"
        self.snapshot = self.model / "snapshots" / cache.REVISION
        self.dest = self.root / "linked input"
        self.output = self.root / "space's output"
        (self.model / "blobs").mkdir(parents=True)
        (self.snapshot / "lookup").mkdir(parents=True)
        files = {
            "unpack.py": b"from pathlib import Path\nHERE = Path(__file__).resolve().parent\n",
            **{f"lookup/{i:03}.tern": f"example {i}".encode() for i in range(128)},
            **{f"top{i}": f"part {i}".encode() for i in range(20)},
        }
        lines = []
        for name, data in files.items():
            lines.append(f"{self.link(name, data)}  {name}\n")
        manifest = self.link("SHA256SUMS", "".join(lines).encode())
        constants = patch.multiple(
            cache, MANIFEST=manifest, INPUT_BYTES=sum(map(len, files.values()))
        )
        constants.start()
        self.addCleanup(constants.stop)

    def link(self, name, data):
        sha = hashlib.sha256(data).hexdigest()
        blob = self.model / "blobs" / sha
        blob.write_bytes(data)
        (self.snapshot / name).symlink_to(blob)
        return sha

    def run_cli(self, free, *extra):
        args = [
            "from_cache.py",
            str(self.snapshot),
            "--output",
            str(self.output),
            *map(str, extra),
        ]
        text = io.StringIO()
        with (
            patch.object(sys, "argv", args),
            patch.object(cache.shutil, "disk_usage") as usage,
            contextlib.redirect_stdout(text),
        ):
            usage.return_value.free = free
            code = cache.main()
            usage.assert_called_once_with(self.output.parent)
        return code, text.getvalue()

    def test_move_only_script_and_quote_paths(self):
        self.assertFalse(
            ((self.snapshot / "unpack.py").resolve().parent / "SHA256SUMS").exists()
        )
        code, message = self.run_cli(
            200 * cache.GIB, "--prepare", self.dest, "--verify"
        )
        self.assertEqual(code, 0)
        self.assertIn("149 SHA-256 checks passed", message)
        path = self.dest / "unpack.py"
        self.assertEqual(path.resolve(), path)
        self.assertEqual(path.read_bytes(), (self.snapshot / path.name).read_bytes())
        for f in self.snapshot.rglob("*"):
            if f.is_file() and f.name != "unpack.py":
                link = self.dest / f.relative_to(self.snapshot)
                self.assertTrue(link.is_symlink() and link.samefile(f))
        self.assertEqual(
            shlex.split(message.splitlines()[-1]),
            ["python3", "-I", "-B", str(path), str(self.output)],
        )
        self.assertFalse(self.output.exists())
        with self.assertRaises(ValueError):
            cache.outside(self.snapshot, self.dest)

    def test_reserve_and_dry_run(self):
        exact = cache.OUTPUT_BYTES + 5 * cache.GIB
        code, text = self.run_cli(exact)
        self.assertEqual(code, 0)
        self.assertIn("--prepare", text)
        self.assertFalse(self.output.exists() or self.dest.exists())
        code, text = self.run_cli(exact - 1, "--prepare", self.dest)
        self.assertEqual(code, 2)
        self.assertNotIn("python3 -I", text)
        self.assertFalse(self.output.exists())

    def test_protect_snapshot_and_existing_files(self):
        dangling = self.root / "dangling"
        dangling.symlink_to(self.root / "no-file")
        alias = self.root / "alias"
        alias.symlink_to(self.model)
        for dest in [
            self.snapshot / "out",
            self.model / "blobs/new",
            alias / "new",
            self.root,
            dangling,
        ]:
            with self.subTest(path=dest), self.assertRaises(ValueError):
                cache.outside(self.snapshot, dest)

    def test_reject_modified_files(self):
        for name in ["SHA256SUMS", "unpack.py", "lookup/001.tern"]:
            f = self.snapshot / name
            raw = f.read_bytes()
            with self.subTest(file=name), self.assertRaises(ValueError):
                f.write_bytes(b"!" + raw[1:])
                cache.audit(self.snapshot, verify=name.startswith("lookup/"))
            f.write_bytes(raw)
        (self.snapshot / "lookup/042.tern").unlink()
        with self.assertRaises(FileNotFoundError):
            cache.audit(self.snapshot)
