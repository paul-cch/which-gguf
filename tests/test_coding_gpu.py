"""Weight-free regression tests. No network, physical GPU or llama.cpp needed."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/coding_gpu"))
import cache_data  # noqa: E402
import context  # noqa: E402
import fit  # noqa: E402


class CodingGPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models, cls.raw = fit.catalog()

    def test_exact_grid_and_placement_names(self):
        plans = json.loads((ROOT / "docs/coding-models/plans.json").read_bytes())
        expected = {
            source["repo"] + ":" + item["quant"]: (source["revision"], item)
            for source in plans["sources"]
            for item in source["variants"]
        }
        self.assertEqual(self.models.keys(), expected.keys())
        count = 0
        for key, model in self.models.items():
            rev, item = expected[key]
            self.assertEqual(model["revision"], rev)
            self.assertEqual(
                [f["sha256"] for f in model["parts"]],
                [f["sha256"] for f in item["files"]],
            )
            placings = fit.choose(model, "scan")
            self.assertEqual(placings, fit.choose(model, ",".join(placings)))
            count += len(placings) * len(fit.CONTEXTS) * len(fit.CACHES)
            self.assertEqual(placings[0], "0")
            self.assertEqual(fit.choose(model, "0,all,0"), ["0", "all"])
            for invalid in ("00", "999", "1,", "-1", "all --bad"):
                with self.assertRaises(ValueError):
                    fit.choose(model, invalid)
        self.assertEqual(count, 83160)
        self.assertEqual(fit.CONTEXTS[-2:], (131072, 262144))

    def test_external_table_is_separate_from_numbered_parts(self):
        # Record the writes instead of relying on sparse file support in CI.
        model = self.models["ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF:IQ1_S"]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(fit.device, "sparse") as write,
        ):
            paths = fit.materialize(Path(tmp), model, self.raw)
            self.assertEqual(
                [p.name for p in paths], ["sizing-00001-of-00005.gguf", "table.gguf"]
            )
            self.assertEqual(write.call_count, 6)
            for n, (call, item) in enumerate(
                zip(write.call_args_list, model["parts"], strict=True), 1
            ):
                file, header, size = call.args
                self.assertEqual(
                    file.name,
                    f"sizing-{n:05}-of-00005.gguf" if n <= 5 else "table.gguf",
                )
                self.assertEqual(hashlib.sha256(header).hexdigest(), item["template"])
                self.assertEqual(size, item["payload_bytes"])
            args = fit.arguments(paths, "CUDA0", "experts", 32768, "q8_0")
            self.assertEqual(args[args.index("-ngl") + 1], "all")
            self.assertIn("--cpu-moe", args)
            self.assertIn("--no-repack", args)
            self.assertEqual(args[args.index("--ple") + 1], str(paths[1]))

    def test_wrong_device_cannot_produce_a_local_plan(self):
        result = subprocess.CompletedProcess([], 0, stdout=b"fit_memory_breakdown")
        rows = [
            {"kind": "device", "name": "Vulkan0", "self": 100},
            {"kind": "host", "name": "Host", "self": 90},
        ]
        with (
            patch.object(fit.subprocess, "run", return_value=result),
            patch.object(fit.device, "parse_report", return_value=rows),
            self.assertRaisesRegex(ValueError, "chosen device"),
        ):
            fit.measure("fit", ["input"], "CUDA0", "all", 32768, "f16")

    def test_zero_layers_and_ram_cache_are_independent(self):
        for place in ("0", "all", "experts"):
            flags = fit.arguments(["m", "p"], "Vulkan0", place, 262144, "q8_0")
            ram = fit.arguments(["m", "p"], "Vulkan0", place, 262144, "q8_0", True)
            self.assertNotIn("--no-kv-offload", flags)
            self.assertEqual(ram, [*flags, "--no-kv-offload"])
            self.assertEqual(ram[ram.index("-c") + 1], "262144")
            self.assertEqual("--cpu-moe" in ram, place == "experts")
            self.assertEqual(ram[ram.index("-ngl") + 1], "0" if place == "0" else "all")

    def test_placement_matches_reported_buffers(self):
        result = subprocess.CompletedProcess([], 0, stdout=b"fit_memory_breakdown")
        gpu = {
            "kind": "device",
            "name": "Vulkan0",
            "self": 100,
            "model": 0,
            "context": 0,
        }
        host = {"kind": "host", "name": "Host", "self": 90}
        with (
            patch.object(fit.subprocess, "run", return_value=result),
            patch.object(fit.device, "parse_report", return_value=[gpu, host]),
        ):

            def probe(place):
                return fit.measure(
                    "fit", ["input"], "Vulkan0", place, 65536, "f16", True
                )

            self.assertEqual(probe("0")["placement"], "0")
            # A sub-MiB weight allocation can read as zero at -ngl 1.
            self.assertEqual(probe("1")["gpu"]["model"], 0)
            gpu["model"] = 64
            self.assertEqual(probe("all")["gpu"]["model"], 64)
            with self.assertRaisesRegex(ValueError, "weight allocation"):
                probe("0")
            gpu["context"] = 16
            with self.assertRaisesRegex(ValueError, "context memory"):
                probe("all")

    def test_published_precision_checks_and_logs_match(self):
        page, rows = cache_data.collect()
        self.assertEqual(
            cache_data.script(page), (cache_data.PAGE / "logs.js").read_bytes()
        )
        self.assertEqual(sum(r["cache_k"] == "default" for r in rows), 148)
        sample = next(
            r
            for r in rows
            if "Inkling" in r["repo_id"]
            and r["llama_cpp"] == "b13638"
            and r["cache_k"] == "default"
        )
        self.assertEqual(sample["context_bytes"], 8803483648)
        self.assertEqual(sample["kv_mib"], 8392)
        clean = sample["cache_lines"].encode()
        raw = b"private input\n/path/to/run: " + clean + b"\nother output"
        self.assertEqual(context.details(raw)[-1], clean.decode())
        mixed = clean.replace(b"K (f16)", b"K (q4_0)", 1)
        with self.assertRaises(ValueError):
            context.details(mixed)
        with self.assertRaises(ValueError):
            context.details(clean + b"\nllama_kv_cache: size = 111")


if __name__ == "__main__":
    unittest.main()
