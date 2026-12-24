"""The offline picker needs no installed packages, repository files or warm cache."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools.cli_bundle import build


class BundleTest(unittest.TestCase):
    def test_isolated_picker(self):
        with tempfile.TemporaryDirectory() as folder:
            package = Path(folder) / "which-gguf.pyz"
            build(package)
            model = "ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF"
            cmd = [
                sys.executable, "-I", "-S", str(package), model, "--quant", "MXFP4",
                "--check", "--device", "mac", "--kv", "q8_0", "-c", "32k", "-m", "64", "--json",
            ]
            env = dict(os.environ, XDG_CACHE_HOME=folder)
            output = subprocess.check_output(cmd, cwd=folder, env=env, timeout=30)
            (row,) = json.loads(output)
            self.assertEqual(row["total_bytes"], 51290 * 2**20)
            self.assertIn("-ngl all -dev MTL0", row["command"])
            self.assertEqual(list(Path(folder).iterdir()), [package])
