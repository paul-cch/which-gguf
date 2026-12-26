"""Boundary checks for automatic layer selection and privacy of suggested commands."""

import argparse
import contextlib
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import which_gguf_device as planner
import which_gguf_pick as pick

BASE = Path(__file__).resolve().parents[1]
META = {
    "context_tokens": 8192,
    "kv_type": "q8_0/q4_0",
    "cpu_moe": False,
    "kv_offload": True,
}


def row(kind, name, size):
    return {
        "kind": kind,
        "name": name,
        "self": size,
        "model": size,
        "context": 0,
        "compute": 0,
    }


def option(layers, system, gpu, repack=0, **more):
    rows = [row("device", "Vulkan0", gpu), row("host", "Host", system)]
    if repack:
        rows.append(row("buffer_type", "CPU_REPACK", repack))
    return {"gpu_layers": str(layers), "rows": rows, **more}


def report_and_choice(runs, ram, vram=None, **meta):
    report = {**META, **meta, "runs": runs}
    return pick.select(report, pick.Budget("Vulkan0", ram, vram, vram is None, False))


class Choices(unittest.TestCase):
    def test_rounding_separate_and_unified(self):
        runs = [option(12, 8190, 4095, 1)]
        for ram, gpu, expected in [
            (8193, 4096, "fit"),
            (8192, 4096, "over"),
            (8193, 4095, "over"),
            (12289, None, "fit"),
            (12288, None, "over"),
        ]:
            choice = report_and_choice(runs, ram, gpu)
            self.assertEqual(choice["state"], expected)
            self.assertEqual(choice["host_mib"], 8191)
            self.assertEqual("server" in choice, expected == "fit")
        runs[0]["rows"].append(row("buffer_type", "Extra 4", 1))
        with self.assertRaises(ValueError):
            report_and_choice(runs, 20000)

    def test_swap_priority_between_expert_modes(self):
        runs = [
            option("all", 100, 1100, n_cpu_moe=2),
            option("all", 200, 1000, n_cpu_moe=3),
            option("all", 300, 900, n_cpu_moe=4),
        ]
        cpu = report_and_choice(runs[::-1], 301, 1001, no_repack=True)
        self.assertEqual(cpu["server"][-3:], ["--no-repack", "-ncmoe", "3"])
        runs = [option("all", 200, n + 80, moe_cache_mib=n) for n in (1024, 0, 2048)]
        gpu = report_and_choice(runs, 250, 1500, no_repack=True, cpu_moe=True)
        self.assertEqual(
            gpu["server"][-4:], ["--cpu-moe", "--no-repack", "--moe-cache-mib", "1024"]
        )

    def test_full_request_and_nearest_overflow(self):
        runs = [option("all", 330, 1000), option(30, 330, 1000), option(20, 490, 840)]
        self.assertEqual(report_and_choice(runs, 502, 1001)["index"], 0)
        self.assertEqual(report_and_choice(runs, 502, 1000)["index"], 2)
        closest = report_and_choice(runs, 480, 841)
        self.assertEqual((closest["index"], closest["state"]), (2, "over"))
        self.assertNotIn("download", closest)
        self.assertNotIn("server", closest)
        for changed in ("CUDA0", "Device 1"):
            runs[0]["rows"][0]["name"] = changed
            with self.assertRaises(ValueError):
                report_and_choice(runs, 9999, 9999)

    def test_select_known_glimmer_and_keep_flags(self):
        v = json.loads((BASE / "tools/fit/glimmer.json").read_bytes())
        v["kv_offload"] = False
        b = {"parts": v["files"], "repo": v["repo"], "revision": v["revision"]}
        result = pick.select(
            v, pick.Budget("Vulkan0", 11 * 1024, 7 * 1024, False, False), b
        )
        self.assertEqual(result["device_mib"], 4687)
        self.assertEqual(result["host_mib"], 6479)
        args = result["server"]
        for key, value in {
            "-ctk": "q8_0",
            "-ctv": "q4_0",
            "--fit": "off",
            "-np": "1",
            "-dev": "Vulkan0",
            "-ngl": "26",
            "-c": "32768",
        }.items():
            self.assertEqual(args[args.index(key) + 1], value)
        self.assertIn("--no-kv-offload", args)
        self.assertIn("--offline", args)
        self.assertIn("--no-mmproj", args)
        self.assertEqual(args[2], f"gguf-{v['revision'][:8]}/" + b["parts"][0]["path"])
        self.assertIn(v["revision"], result["download"])

    def test_split_command_is_pinned_and_rejects_bad_names(self):
        b = {
            "repo": "owner/model",
            "revision": "e" * 40,
            "parts": [
                {"bytes": i, "path": f"Q4/main-0000{i}-of-00002.gguf"} for i in [1, 2]
            ],
        }
        item = pick.commands(b, [])
        self.assertEqual(item["download_bytes"], 3)
        self.assertEqual(item["download"][3:5], [p["path"] for p in b["parts"]])
        self.assertTrue(item["server"][2].endswith(b["parts"][0]["path"]))
        for field in (
            "path with space",
            "Q4/../../local.gguf",
            "-c",
            "file$HOME",
            "plain.gguf",
            "Q4/main-00001-of-00002.gguf",
        ):
            b["parts"][1]["path"] = field
            with self.assertRaises(ValueError):
                pick.commands(b, [])


class Budgets(unittest.TestCase):
    def test_usable_gib_floor_and_headroom(self):
        self.assertEqual(pick.gib("0.125"), 128)
        self.assertEqual(pick.gib("6.999999"), 7167)
        self.assertEqual(pick.usable(2048, "RAM"), 1024)
        self.assertEqual(pick.usable(20001, "RAM"), 18000)
        with self.assertRaises(ValueError):
            pick.usable(1024, "RAM")
        for text in ["", "NaN", "1e2", "0", "-1", "1GiB", "4096.0001", "0.000976"]:
            with self.assertRaises(argparse.ArgumentTypeError):
                pick.gib(text)

    def test_budgets_are_consistent_with_the_device(self):
        def prepare(device, **options):
            args = argparse.Namespace(
                device=device,
                gpu_layers=None,
                moe_cache_mib=None,
                n_cpu_moe=None,
                **{**dict.fromkeys(("ram", "vram", "unified")), **options},
            )
            with patch.object(pick, "devices", return_value=(device, 8192)):
                return pick.prepare("binary", args)

        self.assertEqual(prepare("none", ram=777).ram, 777)
        self.assertTrue(prepare("MTL0", unified=123).shared)
        self.assertFalse(prepare("CUDA0", ram=123, vram=345).shared)
        for device, kw in [
            ("none", {"vram": 100}),
            ("MTL0", {"ram": 400, "vram": 800}),
            ("CUDA0", {"ram": 800}),
            ("Vulkan0", {"unified": 100, "vram": 200}),
        ]:
            with self.assertRaises(ValueError):
                prepare(device, **kw)

    def test_cgroup_parent_and_leaf(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, limit, high, current in (
                ("app", "2200", "max", "900"),
                ("app/a", "max", "1900", "400"),
            ):
                target = root / name
                target.mkdir()
                for kind, n in [("max", limit), ("high", high), ("current", current)]:
                    (target / ("memory." + kind)).write_text(n)
            self.assertEqual(pick.linux_limit(2600, "0::/app/a", root), 1300)
            self.assertEqual(pick.linux_limit(700, "0::/app/a", root), 700)
            target = root / "memory"
            target.mkdir()
            (target / "memory.limit_in_bytes").write_text("777")
            (target / "memory.usage_in_bytes").write_text("500")
            self.assertEqual(pick.linux_limit(999, "1:memory:/", root), 277)
            with self.assertRaises(ValueError):
                pick.linux_limit(999, "0::/../a", root)

    def test_one_known_device_and_ambiguous_names(self):
        def probe(lines, want=None):
            data = ("Available devices:\n" + lines).encode()
            fake = subprocess.CompletedProcess([], 0, data, b"")
            with patch.object(subprocess, "run", return_value=fake) as call:
                result = pick.devices("llama-fit-params", want)
                self.assertEqual(call.call_args.kwargs["env"]["HF_HUB_OFFLINE"], "1")
                return result

        v = "  Vulkan0: private (type, driver) (15000 MiB, 14000 MiB free)\n"
        c = "  CUDA0: private (8000 MiB, 3000 MiB free)\n"
        self.assertEqual(probe("  (none)\n"), ("none", 0))
        self.assertEqual(probe(v), ("Vulkan0", 14000))
        self.assertEqual(probe(v + c, "CUDA0"), ("CUDA0", 3000))
        for bad in (v + c, v + v, "", "private\n", v.replace("14000", "15001")):
            with self.assertRaisesRegex(ValueError, "one offload device"):
                probe(bad)


class SelectionCLI(unittest.TestCase):
    def invoke(self, options, projections):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "secret.gguf"
            file.touch()
            out = io.StringIO()
            calls = []

            def run(binary, path, args, n, **kwargs):
                calls.append(n)
                return option(n, *projections[n])

            with (
                patch.object(planner.shutil, "which", return_value="test"),
                patch.object(planner, "probe", side_effect=run),
                patch.object(pick, "devices", return_value=("Vulkan0", 16384)),
                patch.object(pick, "slots", return_value=(5, 8192)),
                contextlib.redirect_stdout(out),
            ):
                code = planner.main(["--file", str(file), "--json", *options])
            self.assertNotIn("secret", out.getvalue())
            self.assertNotIn(str(file), out.getvalue())
            return code, json.loads(out.getvalue()), calls

    def test_preflight_follows_physical_expert_weights_and_scans_all_shards(self):
        snapshot = planner.bundle(True)
        for repo, quant, limit in [
            ("unsloth/Qwen3.5-9B-GGUF", "Q4_K_M", 0),
            ("unsloth/Inkling-2-Mini-GGUF", "UD-IQ4_XS", 24),
            ("unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF", "UD-Q4_K_XL", 38),
            ("unsloth/DeepSeek-V4.1-Flash-1214-GGUF", "UD-Q4_K_XL", 40),
        ]:
            build, data = planner.select(snapshot, repo, quant)
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                # The expert preflight needs just the directories, even for
                # metadata-only part 1 and MoE tensors on later shards.
                for part in build["parts"]:
                    (folder / Path(part["path"]).name).write_bytes(
                        data[part["template"]]
                    )
                first = folder / Path(build["parts"][0]["path"]).name
                self.assertEqual(pick.local_experts(first, planner.expert_end), limit)
                with (
                    patch.object(
                        planner.shutil, "which", return_value="llama-fit-params"
                    ),
                    patch.object(planner, "probe", side_effect=AssertionError),
                ):
                    flags = (
                        ["--n-cpu-moe", str(limit + 1)]
                        if limit
                        else ["--moe-cache-mib", "1024"]
                    )
                    err = io.StringIO()
                    with (
                        contextlib.redirect_stderr(err),
                        self.assertRaises(SystemExit) as failure,
                    ):
                        planner.main(["--file", str(first), "--offline", *flags])
                    self.assertEqual(failure.exception.code, 1)
                    self.assertIn(
                        f"at most {limit}" if limit else "no routed expert",
                        err.getvalue(),
                    )
                    self.assertNotIn(str(first), err.getvalue())
                if len(build["parts"]) > 1:
                    (folder / Path(build["parts"][-1]["path"]).name).unlink()
                    with self.assertRaisesRegex(ValueError, "all numbered shards"):
                        pick.local_experts(first, planner.expert_end)

    def test_specific_cache_error_is_private_and_does_not_change_requested_options(
        self,
    ):
        failure = subprocess.CompletedProcess(
            [],
            -6,
            b"",
            b"/secret/source.cpp:1407: pre-allocated tensor (cache_k_l0 (view)) "
            b"in a buffer (Vulkan0) that cannot run the operation (SET_ROWS)\n",
        )
        args = argparse.Namespace(
            context=131072,
            kv="f16",
            device="Vulkan0",
            cpu_moe=False,
            no_kv_offload=False,
        )
        with patch.object(subprocess, "run", return_value=failure) as call:
            with self.assertRaisesRegex(ValueError, "--no-kv-offload") as error:
                planner.probe("fit", "file.gguf", args, "all")
        self.assertEqual(call.call_count, 1)
        self.assertNotIn("secret", str(error.exception))
        self.assertFalse(args.no_kv_offload)

    def test_descending_stops_at_first_match_without_assuming_monotonicity(self):
        plans = {
            "all": (200, 1111),
            "5": (260, 1140),
            "4": (700, 1024),
            "3": (660, 1023),
            "2": (720, 1000),
            "1": (980, 1026),
            "0": (1140, 100),
        }
        flags = ["--ram", "1", "--vram", "1"]
        code, result, calls = self.invoke(flags, plans)
        self.assertEqual((code, calls), (0, ["all", "5", "4", "3"]))
        index = result["selection"]["index"]
        self.assertEqual(result["runs"][index]["gpu_layers"], "3")
        code, full, calls = self.invoke(
            flags + ["--gpu-layers", "2,1,0,all,4,3,5"], plans
        )
        self.assertEqual(len(calls), 7)
        self.assertEqual(full["selection"]["server"], result["selection"]["server"])
        code, over, calls = self.invoke(["--unified", "1"], plans)
        self.assertEqual((code, len(calls)), (3, 7))
        self.assertEqual(over["selection"]["state"], "over")
        self.assertNotIn("server", over["selection"])

    def test_default_still_produces_the_original_device_report(self):
        code, result, calls = self.invoke([], {"all": (100, 3000)})
        self.assertEqual((code, calls), (0, ["all"]))
        self.assertNotIn("selection", result)
        self.assertEqual(result["schema"], "which-gguf-device/1")

    def test_auto_limits_use_both_shared_and_device_caps_without_export(self):
        with patch.object(pick, "host_memory", return_value=7744):
            code, result, calls = self.invoke(
                ["--pick"], {"all": (3000, 4000), "5": (2700, 4000)}
            )
        self.assertEqual((code, calls), (0, ["all", "5"]))
        self.assertEqual(result["selection"]["server"][2], "./model.gguf")
        for value in ("7744", "6720", "16384", "14745"):
            self.assertNotIn(value, json.dumps(result))


if __name__ == "__main__":
    unittest.main()
