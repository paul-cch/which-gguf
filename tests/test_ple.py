"""The identity checks and all comparisons run without network access or model files."""

import os
import unittest
from unittest.mock import patch

from tools.engram import ple_fit as fit

if os.name == "posix":
    from tools.engram import ple_quality as q


class FitTests(unittest.TestCase):
    def test_device_rows(self):
        plan = "Vulkan0 10245 280 28 \nHost 3352 0 123\n"
        self.assertEqual(fit.parse(plan, "Vulkan0")["Host"]["weights"], 3352)
        for text in (
            plan * 2,
            "Host 33 0 123\n",
            plan.replace("3352", "-1"),
            plan + "junk",
        ):
            with self.assertRaises(ValueError):
                fit.parse(text, "Vulkan0")
        with self.assertRaises(ValueError):
            fit.parse(plan, "cpu")

    def test_reject_ambiguous_commands(self):
        for bad in (257, 0, 1048832):
            with self.assertRaises(ValueError):
                fit.arguments("cpu", bad, "q8_0", "auto", "all")
        for device, layers in (("cuda 0", "1"), ("cpu", "42"), ("CUDA0", "43")):
            with self.assertRaises(ValueError):
                fit.arguments(device, 2048, "q8_0", "auto", layers)
        flags = fit.arguments("Vulkan0", 262144, "q8_0", "auto", "all", True, True)
        self.assertIn("--no-kv-offload", flags)
        self.assertIn("--cpu-moe", flags)
        self.assertIn("--offline", flags)
        self.assertEqual(flags[flags.index("-ctv") + 1], "q8_0")

    def test_unsupported_cache_has_a_suggestion_and_no_silent_fallback(self):
        with patch.object(fit.sp, "run") as run:
            run.return_value.returncode = -6
            run.return_value.stderr = (
                "cache_k_l3 in a buffer that cannot run the operation (SET_ROWS)"
            )
            with self.assertRaisesRegex(ValueError, "Try --no-kv-offload"):
                fit.estimate(
                    "fit", "first", "table", "Vulkan0", 262144, "f16", "auto", "all"
                )
            run.assert_called_once()


@unittest.skipUnless(os.name == "posix", "Study runs on Linux")
class ChoiceTests(unittest.TestCase):
    def test_header_sizes_and_default_loading(self):
        for key in q.NAMES:
            entry = q.files["tables"][key]
            self.assertEqual(entry["bytes"], entry["row_bytes"] * 160003584 + 192)
            size = entry["bytes"]
            pages = (size + 4095) // 4096 * 4
            for mode in ("auto", "on"):
                lazy = size - 192 if mode == "on" or key != "Q1_0" else 0
                log = (
                    f"ple mode={mode} lazy_bytes={lazy} parameters=56376690560\n"
                    f"ple phase=loaded mapped_kib={pages} rss_kib=0\n"
                    f"ple phase=scored mapped_kib={pages} rss_kib=4096\n"
                )
                info = q.measure_log(log, key, mode)
                self.assertEqual(info["lazy_bytes"], lazy)
                self.assertEqual(info["table_rss_kib"]["scored"], 4096)
                for bad in (
                    log.replace(f"lazy_bytes={lazy}", "lazy_bytes=12"),
                    log.replace("rss_kib=4096", "rss_kib=0"),
                    log.replace(f"mapped_kib={pages}", "mapped_kib=42"),
                    log + log,
                ):
                    with self.assertRaises(ValueError):
                        q.measure_log(bad, key, mode)

    def test_pairs_controls_and_dataset_boundaries(self):
        labels = [1] * q.wino.ITEMS
        runs = {}
        for j, name in enumerate(q.NAMES):
            parts = {
                case: {
                    i: (3, 5, 6, 1 if i != j else -1) for i in q.wino.indices(case[0])
                }
                for case in q.expected(name)
            }
            if name == "Q1_0":
                parts[0, 8, "on"][0] = (3, 5, 6, -1)
            summary, scored = q.summarize(parts, labels)
            self.assertEqual(summary["overall"]["correct"], 1266)
            self.assertEqual(summary["serial"]["changed"], 0)
            if name == "Q1_0":
                self.assertEqual(summary["force_on_0"]["lost"], [0])
            runs[name] = (q.identity(name, "f" * 64), scored)
            del parts[5, 8, "auto"][5]
            with self.assertRaises(ValueError):
                q.summarize(parts, labels)
        output = q.combine(runs, labels)
        self.assertEqual(len(output["comparisons"]), 6)
        for row in output["comparisons"]:
            self.assertEqual(row["changed"], 2)
            self.assertEqual(row["gained"], [q.NAMES.index(row["reference"])])
            self.assertEqual(row["lost"], [q.NAMES.index(row["table"])])
        runs["Q1_0"][0]["binary_sha256"] = "b" * 64
        with self.assertRaises(ValueError):
            q.combine(runs, labels)
