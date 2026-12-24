"""Exercise the stand-alone checker without reading model weights or downloading anything."""

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from tools.cache_study import kv_check as check

LOG = """llama_context: n_seq_max = 1
llama_context: n_ctx = 512
llama_context: n_batch = 512
llama_context: n_ubatch = 128
llama_context: flash_attn = enabled
n_threads = 2 (n_threads_batch = 2)
llama_kv_cache: size = 4.57 MiB (512 cells), K ({k}): 2.99 MiB, V ({v}): 1.58 MiB
llama_kv_cache: size = 1.53 MiB (512 cells), K ({k}): 1.00 MiB, V ({v}): 0.53 MiB
calculating perplexity over 2 chunks, n_ctx=512, batch_size=512, n_seq=1
[1]10.3400,[2]13.9400,
Final estimate: PPL = 13.9400 +/- 0.78435
"""


class LocalCheck(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.model = self.root / "private model.gguf"
        self.model.write_bytes(b"GGUF model")
        self.corpus = self.root / "personal.txt"
        self.corpus.write_text("private sample")

    def test_multiple_allocations_and_rejections(self):
        def read(log):
            return check.parse(log, "q8_0", "q4_0", 512, 2, 2)

        log = LOG.format(k="q8_0", v="q4_0")
        self.assertAlmostEqual(read(log)["kv_mib"], 6.10)
        for part, replacement in [
            ("4.57 MiB", "4.50 MiB"),
            ("V (q4_0)", "V (f16)"),
            ("1.53 MiB", "1.53 GB"),
            ("[2]", "[3]"),
            ("PPL = 13.9400", "PPL = 13.9401"),
            ("enabled", "disabled"),
            ("n_threads = 2", "n_threads = 4"),
            ("2 chunks", "1 chunks"),
            ("n_seq_max = 1", "n_seq_max = 2"),
        ]:
            with self.subTest(field=part), self.assertRaises(ValueError):
                read(log.replace(part, replacement, 1))
        with self.assertRaises(ValueError):
            read(log.split("Final estimate")[0])

    def test_snapshot_links_and_input_change(self):
        first, second = [self.root / f"model-{i:05d}-of-00002.gguf" for i in [1, 2]]
        first.symlink_to(self.model)
        with self.assertRaises(ValueError):
            check.inputs(first, self.corpus)
        second.write_bytes(b"GGUF shard")
        with self.assertRaises(ValueError):
            check.inputs(second, self.corpus)
        files = check.inputs(first, self.corpus)
        self.assertEqual(files, [first, second, self.corpus])
        before = check.stamp(files)
        self.model.write_bytes(b"GGUF changed model")
        self.assertNotEqual(before, check.stamp(files))
        with self.assertRaises(ValueError):
            check.inputs(first, self.model)
        with self.assertRaises(ValueError):
            check.inputs(self.corpus, self.corpus)

    def invoke(self, *options, inject=""):
        out, err = io.StringIO(), io.StringIO()
        cases = []

        def run(cmd, **kwargs):
            self.assertNotIn("LLAMA_ARG_MODEL", kwargs["env"])
            self.assertNotIn("HF_TOKEN", kwargs["env"])
            self.assertEqual(kwargs["env"]["HF_HUB_OFFLINE"], "1")
            if cmd[-1] == "--version":
                return subprocess.CompletedProcess(
                    cmd, 0, "build 13638, commit cbe12fcef"
                )
            self.assertIn("--offline", cmd)
            self.assertIn(self.model.absolute(), cmd)
            self.assertEqual("--no-repack" in cmd, "--no-repack" in options)
            cases.append((cmd[-3], cmd[-1]))
            log = LOG.format(k=cmd[-3], v=cmd[-1])
            return subprocess.CompletedProcess(
                cmd, 0, str(self.root) + " private sample\n" + log + inject
            )

        with (
            patch.dict(os.environ, {"LLAMA_ARG_MODEL": "remote", "HF_TOKEN": "unused"}),
            patch.object(check.subprocess, "run", run),
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            code = check.main(
                [
                    str(self.model),
                    str(self.corpus),
                    "--binary",
                    sys.executable,
                    "--json",
                    *options,
                ]
            )
        for private in [
            str(self.root),
            self.model.name,
            self.corpus.name,
            self.corpus.read_text(),
        ]:
            self.assertNotIn(private, out.getvalue() + err.getvalue())
        return code, cases, out.getvalue()

    def test_local_arguments_and_private_output(self):
        for opts, expected in [((), 3), (("--grid", "--no-repack"), 9)]:
            code, cases, raw = self.invoke(*opts)
            self.assertEqual(code, 0)
            self.assertEqual(len(set(cases)), expected)
            self.assertEqual(cases[0], ("f16", "f16"))
            data = json.loads(raw)
            self.assertEqual(data["build"], 13638)
            self.assertEqual(data["predictions_per_setting"], 510)
            self.assertEqual(data["no_repack"], bool(opts))
            self.assertEqual(len(data["results"]), expected)
        code, cases, raw = self.invoke("--no-repack", inject="CPU_REPACK model buffer")
        self.assertEqual((code, len(cases), raw), (1, 1, ""))


if __name__ == "__main__":
    unittest.main()
