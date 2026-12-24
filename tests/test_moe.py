"""Independent device budgets, pinned files and the offline split planner."""

import hashlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import which_gguf_moe as moe
from tools.moe_bundle import build

INK = "unsloth/Inkling-2-Mini-GGUF:UD-IQ4_XS"
DEEP = "unsloth/DeepSeek-V4.1-Flash-1214-GGUF:UD-IQ1_M"
QWEN = "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M"


class SplitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = moe.load(True)

    def invoke(self, *args, status=0):
        with (
            patch.object(moe, "load", return_value=self.data),
            patch.object(moe.plans, "urlopen", side_effect=AssertionError),
            redirect_stdout(io.StringIO()) as out,
            redirect_stderr(io.StringIO()) as err,
        ):
            result = moe.main(["--vram", "7", "--ram", "20", "--offline", "--json", *args])
        self.assertEqual(result, status, err.getvalue())
        if status:
            self.assertEqual(out.getvalue(), "")
            return err.getvalue()
        return json.loads(out.getvalue())

    def test_auto_and_explicit_cache(self):
        item, = self.invoke(INK)["results"]
        plan = item["selected"]
        self.assertEqual(item["largest_clean_fit_mib"], 4096)
        self.assertEqual(plan["device_bytes"], 6457671936)
        self.assertEqual(plan["host_bytes"], 15115240576)
        self.assertEqual(plan["spare_vram_bytes"], 1058520832)
        self.assertIn("--cpu-moe --no-repack --moe-cache-mib 4096", item["flags"])
        over, = self.invoke(INK, "--cache", "5120")["results"]
        self.assertIsNone(over["flags"])
        self.assertAlmostEqual(over["selected"]["spare_vram_bytes"] / 2**20, -5.23, places=2)
        self.assertEqual(over["largest_clean_fit_mib"], 4096)
        self.assertEqual(parse_qs(urlsplit(over["url"]).fragment)["cache"], ["5120"])
        self.assertEqual(len(item["requests"]), 9)
        # Enabling the expert cache adds 12 KiB on the host. Whole MiB hide it.
        self.assertEqual(item["requests"][0]["host_bytes"], 15115228288)
        self.assertTrue(all(r["host_bytes"] == 15115240576 for r in item["requests"][1:]))

    def test_independent_byte_limits(self):
        for gpu, ram in ((6457671936, 15115240576), (6457671935, 15115240576), (6457671936, 15115240575)):
            item, = self.invoke(INK, "--cache", "4096", "--vram", str(gpu / 2**30),
                                "--ram", str(ram / 2**30))["results"]
            fits = gpu == 6457671936 and ram == 15115240576
            self.assertEqual(item["selected"]["within_budgets"], fits)
            self.assertEqual(bool(item["flags"]), fits)

    def test_coverage_and_search_limits(self):
        report = self.invoke("--limit", "3")
        self.assertEqual(report["matching_builds"], 614)
        self.assertEqual(report["within_budgets"], 296)
        self.assertEqual(report["matching_models_within_budgets"], 22)
        self.assertEqual(len(report["results"]), 3)
        self.assertEqual(self.invoke("Inkling 2 IQ4_XS", "--vram", "0")["results"], [])
        self.assertTrue(self.invoke("Inkling 2 IQ4_XS", "--vram", "0", "--all")["results"])
        item, = self.invoke(INK, "--ram", "0")["results"]
        self.assertIsNone(item["largest_clean_fit_mib"])
        self.assertEqual(item["selected"]["requested_mib"], 0)
        self.assertIsNone(item["flags"])

    def test_partial_warning_blocks_flags_and_auto(self):
        fixed, = self.invoke(DEEP, "--cache", "1024", "--vram", "80", "--ram", "512")["results"]
        self.assertEqual(fixed["selected"]["warning"], "partial")
        self.assertTrue(fixed["selected"]["within_budgets"])
        self.assertIsNone(fixed["flags"])
        # Leave exactly enough room for the first warned row.
        gpu = fixed["selected"]["device_bytes"] / 2**30
        auto, = self.invoke(DEEP, "--vram", str(gpu), "--ram", "512")["results"]
        self.assertIsNone(auto["selected"]["warning"])
        self.assertNotEqual(auto["selected"]["requested_mib"], 1024)

    def test_split_file_and_pinned_revision(self):
        result, = self.invoke(QWEN)["results"]
        self.assertEqual(len(result["files"]), 2)
        link = "https://huggingface.co/{}/resolve/{}/{}".format(
            result["repo"], result["revision"], result["files"][1]["path"]
        )
        self.assertEqual(self.invoke(link)["results"], [result])
        self.invoke(link.replace(result["revision"], "f" * 40), status=2)
        self.invoke(link, "--quant", "BF16", status=2)
        self.invoke("unsloth/Qwen3.5-9B-GGUF:Q4_K_M", status=2)
        self.invoke("https://huggingface.co.example/fake/model", status=2)

    def test_unmeasured_requests_do_not_pick_a_nearby_row(self):
        for argv in ([INK, "--cache", "24576"],
                     ["mradermacher/Mixtral-8x7B-Instruct-v0.1-GGUF:Q2_K", "-c", "64k"]):
            result, = self.invoke(*argv)["results"]
            self.assertIsNone(result["selected"])
            self.assertIsNone(result["flags"])
        for args in (["--vram", "nan"], ["--ram", "-1"], ["--cache", "10"], ["-c", "128k"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                moe.arguments(["--vram", "7", "--ram", "20", *args], "test")

    def test_verify_before_decompressing(self):
        blob = b"\x1f\x8bwrong"
        with patch.object(moe.plans.gzip, "decompress", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "match this release"):
                moe.plans.verified(blob, moe.DIGEST)

    def test_zipapp_contains_the_same_data(self):
        with tempfile.TemporaryDirectory() as work:
            app = Path(work) / "offline.pyz"
            build(app)
            before = hashlib.sha256(app.read_bytes()).digest()
            output = subprocess.check_output(
                [sys.executable, "-I", app, INK, "--ram", "20", "--vram", "7", "--json"], cwd=work
            )
            self.assertEqual(json.loads(output), self.invoke(INK))
            self.assertEqual(hashlib.sha256(app.read_bytes()).digest(), before)


if __name__ == "__main__":
    unittest.main()
