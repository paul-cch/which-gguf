"""Verify the offline Glimmer checker without a network or a GPU."""

import importlib.util
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "glimmer_fit", ROOT / "tools/glimmer/split/fit.py"
)
fit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fit)


class GlimmerSplit(unittest.TestCase):
    def test_sizing_file(self):
        raw = fit.layout()
        self.assertEqual(len(raw), 58912)
        self.assertEqual(raw[:4], b"GGUF")
        with tempfile.TemporaryDirectory() as work:
            f = Path(work) / "sizing.gguf"
            fit.device.sparse(f, raw, fit.PAYLOAD)
            self.assertEqual(f.stat().st_size, 8035654688)
            with f.open("rb") as opened:
                self.assertEqual(opened.read(len(raw)), raw)
                self.assertEqual(opened.read(64), bytes(64))

    def test_fixed_placements(self):
        self.assertEqual(len(set(fit.select("scan"))), 110)
        self.assertEqual(
            fit.flags("ffn:33", 8192, "q4_0")[:4], ["-ngl", "all", "--n-cpu-ffn", "33"]
        )
        self.assertIn("1[2-9]", fit.flags("card:4", 8192, "f16")[3])
        for plan in fit.PLACES:
            args = fit.flags(plan, 16384, "q8_0")
            self.assertEqual(args.count("-ot"), int(plan in fit.RULES))
            self.assertEqual(args[-5:], ["-ctk", "q8_0", "-ctv", "q8_0", "--no-repack"])
            self.assertNotIn("--cache-type-k-swa", args)
        for bad in [
            "layers:53",
            "layers:1,layers:1",
            "ffn:all",
            "card:2",
            "layers:01",
            "",
        ]:
            with self.assertRaises(ValueError):
                fit.select(bad)

    def test_offline_process_and_rejection_of_wrong_device(self):
        with (
            patch.dict(
                fit.os.environ, {"LLAMA_ARG_DEVICE": "CUDA1", "HF_TOKEN": "placeholder"}
            ),
            patch.object(subprocess, "run") as run,
        ):
            fit.invoke("llama-fit-params", ["--version"])
            env = run.call_args.kwargs["env"]
            self.assertEqual(env["HF_HUB_OFFLINE"], "1")
            self.assertNotIn("LLAMA_ARG_DEVICE", env)
            self.assertNotIn("HF_TOKEN", env)
        rows = [
            {"name": "Vulkan0", "kind": "device", "self": 3502},
            {"name": "Host", "kind": "host", "self": 4604},
        ]
        with (
            patch.object(
                fit,
                "invoke",
                return_value=subprocess.CompletedProcess(
                    [], 0, b"fit_memory_breakdown"
                ),
            ),
            patch.object(fit.device, "parse_report", return_value=rows),
            self.assertRaisesRegex(ValueError, "selected GPU"),
        ):
            fit.measure(
                "llama-fit-params",
                "sizing.gguf",
                "CUDA0",
                "layers:27",
                8192,
                "q4_0",
            )


if __name__ == "__main__":
    unittest.main()
