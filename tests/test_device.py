import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import which_gguf_device as planner

HOST = {"kind": "host", "name": "Host", "model": 463, "context": 448, "compute": 82, "self": 994}
EXTRA = {"kind": "buffer_type", "name": "CPU_REPACK", "model": 596, "context": 0, "compute": 0, "self": 596}


def event(*rows):
    data = {"unit": "MiB", "rows": rows}
    return json.dumps({"type": "fit_memory_breakdown", "data": data}).encode() + b"\n"


def process(stdout, rc=0):
    return subprocess.CompletedProcess(["test"], returncode=rc, stdout=stdout, stderr=b"private diagnostics")


class DeviceTest(unittest.TestCase):
    def test_numeric_inputs(self):
        self.assertEqual(planner.context("16k"), 16384)
        self.assertEqual(planner.context("512K"), 524288)
        self.assertEqual(planner.context("1m"), 1048576)
        self.assertEqual(planner.layers("0,8,8,16,all"), ["0", "8", "16", "all"])
        for bad in ["-1", "3,all,all;", "1234", "0, 9"]:
            with self.assertRaises(argparse.ArgumentTypeError):
                planner.layers(bad)
        for bad in ["0", "513", "1025k", "2M"]:
            with self.assertRaises(argparse.ArgumentTypeError):
                planner.context(bad)

    def test_layer_ranges_and_nanbeige_cache_pair(self):
        self.assertEqual(planner.layers("0..45"), list(map(str, range(46))))
        self.assertEqual(planner.layers("41..41"), ["41"])
        self.assertEqual(len(planner.layers("100..228")), 129)
        for bad in ["0..129", "1..0", "09..11", "0..45,all", "0..1000", "1...2", "1..", "..5"]:
            with self.assertRaises(argparse.ArgumentTypeError):
                planner.layers(bad)
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder) / "first.gguf"
            f.touch()
            with (patch.object(planner.subprocess, "run", return_value=process(event(HOST))) as run,
                  contextlib.redirect_stdout(io.StringIO()) as output):
                planner.main(["--file", str(f), "--binary", sys.executable, "-c", "24k", "--kv", "q8_0/q5_1",
                              "--gpu-layers", "23..25", "--no-repack", "--json"])
            report = json.loads(output.getvalue())
            self.assertEqual(report["kv_type"], "q8_0/q5_1")
            self.assertEqual(report["context_tokens"], 24576)
            self.assertTrue(report["no_repack"])
            self.assertEqual([r["gpu_layers"] for r in report["runs"]], ["23", "24", "25"])
            self.assertEqual(run.call_count, 3)
            for i, call in enumerate(run.call_args_list, 23):
                cmd = call.args[0]
                self.assertEqual(cmd[cmd.index("-ngl") + 1], str(i))
                self.assertEqual(cmd[cmd.index("-ctk") + 1], "q8_0")
                self.assertEqual(cmd[cmd.index("-ctv") + 1], "q5_1")
                self.assertIn("--no-repack", cmd)
                self.assertIn("--offline", cmd)

    def test_report_rejects_missing_or_ambiguous_information(self):
        for output in [
            b"Host 463 448 82\n", event(EXTRA), event(HOST, HOST), event(HOST) * 2,
            event({**HOST, "self": 0}), event({**HOST, "context": True}), event({**HOST, "compute": -2}),
        ]:
            with self.assertRaises(ValueError):
                planner.parse_report(output)
        self.assertEqual(planner.parse_report(event(HOST, EXTRA)), [HOST, EXTRA])

    @patch.object(planner, "bundle", side_effect=AssertionError("unexpected template access"))
    @patch.object(planner.shutil, "which", return_value="/test/planner")
    @patch.object(planner.subprocess, "run")
    def test_local_file_privacy_and_single_retry(self, run, _binary, _bundle):
        gpu = {**HOST, "kind": "device", "description": "private hardware", "name": "workstation-123"}
        run.side_effect = [process(b"Host 463 448 82\n"), process(event(gpu, HOST, EXTRA))]
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder) / "secret name.gguf"
            f.touch()
            with patch.dict(os.environ, {"LLAMA_ARG_MODEL": "private", "HF_TOKEN": "private"}):
                result = io.StringIO()
                with contextlib.redirect_stdout(result):
                    planner.main(["--file", str(f), "--context", "1M", "--kv", "q8_0/q4_0", "--json"])
            text = result.getvalue()
            for word in ("secret", "private", "workstation", folder):
                self.assertNotIn(word, text)
            rows = json.loads(text)["runs"][0]["rows"]
            self.assertEqual(json.loads(text)["kv_type"], "q8_0/q4_0")
            self.assertEqual(rows[1:], [HOST, EXTRA])
            self.assertEqual(run.call_count, 2)
            for call in run.call_args_list:
                argv = call.args[0]
                self.assertEqual(argv[argv.index("-m") + 1], str(f))
                self.assertEqual(argv[argv.index("-c") + 1], "1048576")
                self.assertEqual(argv[argv.index("-ctk") + 1], "q8_0")
                self.assertEqual(argv[argv.index("-ctv") + 1], "q4_0")
                self.assertIn("--offline", argv)
                self.assertIn("--log-jsonl", argv)
                self.assertEqual(argv[argv.index("--fit-print") + 1], "on")
                self.assertNotIn("LLAMA_ARG_MODEL", call.kwargs["env"])
                self.assertNotIn("HF_TOKEN", call.kwargs["env"])
                self.assertEqual(call.kwargs["env"]["HF_HUB_OFFLINE"], "1")

    def test_log_thread_can_lose_more_than_one_event(self):
        args = argparse.Namespace(context=262144, kv="q8_0/q4_0", device="none", cpu_moe=False, no_kv_offload=False)
        incomplete = process(b'{"type":"log","msg":"printing estimated memory"}\nHost 463 448 82\n')
        with patch.object(planner.subprocess, "run", side_effect=[incomplete, incomplete, process(event(HOST, EXTRA))]):
            self.assertEqual(planner.probe("planner", "ignored", args, "0")["rows"], [HOST, EXTRA])
        with patch.object(planner.time, "monotonic", return_value=0):
            with patch.object(planner.subprocess, "run", side_effect=[incomplete] * 8 + [process(event(HOST, EXTRA))]) as run:
                self.assertEqual(planner.probe("planner", "ignored", args, "0")["rows"], [HOST, EXTRA])
                self.assertEqual(run.call_count, 9)
                self.assertNotIn("--fit-target", run.call_args.args[0])
            with patch.object(planner.subprocess, "run", return_value=incomplete) as run:
                with self.assertRaises(ValueError):
                    planner.probe("planner", "ignored", args, "0")
                self.assertEqual(run.call_count, 33)

    def test_failures_do_not_fall_back_to_incomplete_summary(self):
        args = argparse.Namespace(context=8192, kv="f16", device="none", cpu_moe=False, no_kv_offload=False)
        for output, rc, count in [(b"Host 463 448 82\n", 0, 2), (b"", 1, 1), (b"other", 0, 1)]:
            with patch.object(planner.subprocess, "run", return_value=process(output, rc)) as run:
                with self.assertRaises(ValueError):
                    planner.probe("planner", "ignored", args, "0")
                self.assertEqual(run.call_count, count)

    def test_expert_cache_sizes_and_shared_layout(self):
        self.assertEqual(planner.cache_sizes("0,1024,4096,1024"), [0, 1024, 4096])
        for bad in ["-1", "1.5", "3,all", "6GiB", "131073", "1,", "0," * 32 + "1"]:
            with self.assertRaises(argparse.ArgumentTypeError):
                planner.cache_sizes(bad)
        args = argparse.Namespace(context=32768, kv="f16", device=None, cpu_moe=False, no_kv_offload=False)
        gpu = {**HOST, "kind": "device", "name": "Vulkan0"}
        for n in (0, 4096):
            with patch.object(planner.subprocess, "run", return_value=process(event(gpu, HOST))) as call:
                result = planner.probe("planner", "ignored", args, "all", n)
                self.assertEqual(result["moe_cache_mib"], n)
                cmd = call.call_args.args[0]
                self.assertEqual(cmd[-4:], ["--cpu-moe", "--no-repack", "--moe-cache-mib", str(n)])
        with patch.object(planner.subprocess, "run", return_value=process(event(HOST))):
            with self.assertRaisesRegex(ValueError, "offload device"):
                planner.probe("planner", "ignored", args, "all", 1024)

    def test_cache_sweep_rejects_conflicting_device_or_layer_sweep(self):
        for device, layers in (("none", ["all"]), (None, ["0", "all"])):
            args = argparse.Namespace(binary=sys.executable, device=device, gpu_layers=layers, moe_cache_mib=[0, 1024])
            with self.assertRaisesRegex(ValueError, "gpu-layers"):
                planner.run(args)

    def test_expert_count_ranges_and_conflicts(self):
        self.assertEqual(planner.expert_counts("0..40"), list(range(41)))
        self.assertEqual(planner.expert_counts("7..7"), [7])
        self.assertEqual(planner.expert_counts("0,14,16,14,18"), [0, 14, 16, 18])
        for bad in ["0..129", "5..1", "1..", "0..3,5", "00", "1.5", "-1", "", "1, 2", "1," * 129 + "1"]:
            with self.assertRaises(argparse.ArgumentTypeError):
                planner.expert_counts(bad)
        base = {"binary": sys.executable, "device": None, "gpu_layers": ["all"],
                "n_cpu_moe": [0, 14], "cpu_moe": False}
        for override in [{"moe_cache_mib": [0]}, {"gpu_layers": ["0"]}, {"device": "none"}, {"cpu_moe": True}]:
            with self.assertRaisesRegex(ValueError, "n-cpu-moe"):
                planner.run(argparse.Namespace(**(base | override)))

    @patch.object(planner.shutil, "which", return_value="/test/planner")
    @patch.object(planner.subprocess, "run")
    def test_cpu_expert_layers_active_at_zero_and_reports(self, run, _binary):
        gpu = {**HOST, "kind": "device", "name": "CUDA0", "description": "private hardware"}
        run.return_value = process(event(gpu, HOST))
        repo = "unsloth/Qwen4-35B-A3B-GGUF"
        args = [repo, "--quant", "UD-IQ4_XS", "-c", "32k", "--kv", "q8_0", "--offline"]
        result = io.StringIO()
        with (
            patch.dict(os.environ, {"LLAMA_ARG_CPU_MOE": "true", "HUGGING_FACE_HUB_TOKEN": "private"}),
            contextlib.redirect_stdout(result),
        ):
            planner.main(args + ["--n-cpu-moe", "0,14,16,18", "--json"])
        self.assertNotIn("private", result.getvalue())
        report = json.loads(result.getvalue())
        self.assertTrue(report["no_repack"])
        self.assertFalse(report["cpu_moe"])
        self.assertEqual(report["repo"], repo)
        self.assertEqual([r["n_cpu_moe"] for r in report["runs"]], [0, 14, 16, 18])
        self.assertEqual(run.call_count, 4)
        for call, count in zip(run.call_args_list, (0, 14, 16, 18), strict=True):
            cmd = call.args[0]
            self.assertEqual(cmd[-3:], ["--no-repack", "-ncmoe", str(count)])
            self.assertEqual(cmd[cmd.index("-ngl") + 1], "all")
            self.assertNotIn("--cpu-moe", cmd)
            self.assertNotIn("--moe-cache-mib", cmd)
            self.assertNotIn("LLAMA_ARG_CPU_MOE", call.kwargs["env"])
            self.assertNotIn("HUGGING_FACE_HUB_TOKEN", call.kwargs["env"])
            self.assertFalse(Path(cmd[cmd.index("-m") + 1]).exists())
        with contextlib.redirect_stdout(result):
            planner.render(report)
        self.assertIn("stayed the same", result.getvalue())
        run.return_value = process(event(HOST))
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            planner.main(args + ["-ncmoe", "0"])
        self.assertIn("offload device", err.getvalue())

    def test_metal_uses_a_stable_label_without_a_device_description(self):
        device = {**HOST, "kind": "device", "name": "MTL0", "description": "private machine"}
        self.assertEqual(planner.parse_report(event(device, HOST))[0]["name"], "MTL0")
        self.assertEqual(planner.buffer_label("device", "MTL0 private", 1), "Device 1")
        self.assertEqual(planner.buffer_label("device", "MTL1234", 2), "Device 2")

    @patch.object(planner.shutil, "which", return_value="/test/planner")
    @patch.object(planner.subprocess, "run")
    def test_expert_setting_refuses_dense_or_out_of_range_before_probe(self, run, _binary):
        for repo, quant, reason in [
            ("unsloth/Qwen3.5-9B-GGUF", "Q4_K_M", "no routed expert"),
            ("unsloth/Qwen4-35B-A3B-GGUF", "UD-IQ2_XXS", "at most 40"),
        ]:
            with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
                planner.main([repo, "--quant", quant, "--offline", "--n-cpu-moe", "0..41"])
            self.assertIn(reason, err.getvalue())
        run.assert_not_called()

    def test_digest_and_offline_archive(self):
        raw = planner.bundle(offline=True)
        with self.assertRaisesRegex(ValueError, "checksum"):
            planner.verify(raw[:-1] + bytes([raw[-1] ^ 1]))
        build, data = planner.select(raw, "unsloth/Qwen4-35B-A3B-GGUF", "ud-q4_k_m")
        self.assertEqual(len(build["parts"]), 2)
        with tempfile.TemporaryDirectory() as tmp:
            first = planner.prepare(Path(tmp), build, data)
            self.assertEqual(first.name, "sizing-00001-of-00002.gguf")
            for path, part in zip(sorted(Path(tmp).glob("*.gguf")), build["parts"], strict=True):
                self.assertEqual(path.stat().st_size, part["header_bytes"] + part["payload_bytes"])
                with path.open("rb") as stream:
                    self.assertEqual(stream.read(4), b"GGUF")
                    stream.seek(-20, 2)
                    self.assertEqual(stream.read(20), b"\0" * 20)

    def test_missing_offline_archive_does_not_use_the_network(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"XDG_CACHE_HOME": folder}):
            with patch.object(planner, "__file__", str(Path(folder) / "helper.py")), patch.object(planner, "urlopen") as request:
                with self.assertRaisesRegex(ValueError, "missing"):
                    planner.bundle(True)
                request.assert_not_called()


if __name__ == "__main__":
    unittest.main()
