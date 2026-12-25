"""Check the Vulkan launcher's safety and reporting without a GPU or a model."""

from __future__ import annotations

import contextlib
import csv
import importlib.util
import io
import json
import subprocess as sp
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
sys.path.insert(0, str(PROJECT))
SPEC = importlib.util.spec_from_file_location("neutrino_vulkan", HERE / "run.py")
run = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(run)


def cases():
    rows = [
        [
            "backend_name",
            "op_name",
            "op_params",
            "test_mode",
            "supported",
            "error_message",
            "backend_reg_name",
        ]
    ]
    for name, count in run.EXPECTED.items():
        rows.extend(
            ["Vulkan1", name, f"n=1,case={i}", "test", "1", "", ""]
            for i in range(count)
        )
    return rows


def encoded(rows):
    out = io.StringIO(newline="")
    csv.writer(out, quoting=csv.QUOTE_ALL).writerows(rows)
    return out.getvalue()


class Check(unittest.TestCase):
    def compare(self, rows, status=0):
        proc = sp.CompletedProcess(
            [], status, encoded(rows).encode(), b"private GPU description"
        )
        with patch.object(run.sp, "run", return_value=proc) as call:
            data = run.compare("Vulkan1")
        self.assertNotIn("private", json.dumps(data))
        args = call.call_args.args[0]
        self.assertEqual(args[args.index("-b") + 1], "Vulkan1")
        self.assertNotIn("-m", args)
        return data

    def test_complete_comparison_and_failure(self):
        rows = cases()
        self.assertEqual(len(rows), 393)
        self.assertTrue(self.compare(rows)["all_passed"])
        self.assertFalse(self.compare(rows, 1)["all_passed"])
        rows[1][5] = "compare failed"
        result = self.compare(rows)
        self.assertEqual(result["failed"], 1)
        self.assertFalse(result["all_passed"])

    def test_software_vulkan_skips(self):
        rows = cases()
        for row in rows[1:]:
            if row[1] in ("INKLING2_nf", "INKLING2_nf_centroids", "MUL_MAT_ID_TB"):
                row[4:6] = ["0", "not supported"]
            if row[1].startswith("INKLING2_nf"):
                row[0] = "Vulkan1, Vulkan1"
        result = self.compare(rows)
        self.assertFalse(result["all_passed"])
        self.assertEqual(
            (result["passed"], result["unsupported"], result["failed"]), (252, 140, 0)
        )

    def test_missing_duplicate_or_mixed_devices(self):
        rows = cases()
        for candidate in (
            [],
            rows[:1],
            rows[:-1],
            [*rows[:-1], rows[-2]],
            [*rows, rows[-1]],
        ):
            with self.assertRaises(ValueError):
                run.report(encoded(candidate), "Vulkan1")
        for device in ("Vulkan0", "Vulkan1, CPU", "Vulkan1, Vulkan1"):
            rows[1][0] = device
            with self.assertRaises(ValueError):
                run.report(encoded(rows), "Vulkan1")
        rows[1][4:6] = ["0", "not supported"]
        rows[1][0] = "Vulkan1, Vulkan2"
        with self.assertRaises(ValueError):
            run.report(encoded(rows), "Vulkan1")

    def test_model_digest_not_size_alone(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(run, "SIZE", 4):
            path = Path(tmp) / "wrong.gguf"
            path.write_bytes(b"GGUF")
            with self.assertRaisesRegex(ValueError, "checksum"):
                run.verify(path)

    def test_reject_ambiguous_modes_and_invalid_values(self):
        for command in (
            "--server --fit",
            "--server hello",
            "--check --device none",
            "--verify --json",
            "--device cpu0",
            "--device none -ngl all",
            "--threads 0",
            "--limit 512 -c 512",
            "--kv q8_0/q3",
            "-c 129k",
            "-ngl 49",
            "-ngl 8,all",
            "--fit -ngl 2,49",
            "--device Vulkan01",
            "--check --fit",
        ):
            with (
                self.subTest(command=command),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as exc,
            ):
                run.parse(command.split())
            self.assertEqual(exc.exception.code, 2)

    def test_loopback_and_offline_modes(self):
        args = run.parse(["--server", "--device", "none"])
        cmd = run.command(args)
        self.assertEqual(cmd[cmd.index("--host") + 1], "127.0.0.1")
        self.assertIn("--no-webui", cmd)
        self.assertEqual(cmd[cmd.index("-ngl") + 1], "0")
        self.assertIn("--offline", cmd)
        prompt = "write 'four'; $(echo 4)"
        cmd = run.command(
            run.parse(["--kv", "q8_0/q4_0", "--device", "Vulkan1", "-c", "32k", prompt])
        )
        self.assertEqual(cmd[-2:], ["-p", prompt])
        for opt, val in (
            ("-c", "32768"),
            ("-ctk", "q8_0"),
            ("-ctv", "q4_0"),
            ("--device", "Vulkan1"),
            ("-ngl", "all"),
        ):
            self.assertEqual(cmd[cmd.index(opt) + 1], val)
        self.assertIn("--single-turn", cmd)
        self.assertIn("--offline", cmd)

    def test_cpu_plan_cannot_masquerade_as_vulkan(self):
        args = run.parse(["--fit"])
        fake = {
            "gpu_layers": "all",
            "rows": [{"kind": "host", "name": "Host", "model": 4976}],
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(run, "HERE", Path(tmp)),
            patch.object(run.planner, "probe", return_value=fake) as probe,
        ):
            template = PROJECT / "data/neutrino-2/packed/trellis-shape.xz"
            (Path(tmp) / "shape.xz").write_bytes(template.read_bytes())
            with self.assertRaisesRegex(ValueError, "No model allocation"):
                run.fit(args)
            self.assertFalse(probe.call_args.args[1].exists())
            (Path(tmp) / "shape.xz").write_bytes(run.lzma.compress(b"wrong"))
            with self.assertRaisesRegex(ValueError, "template"):
                run.fit(args)
            self.assertEqual(probe.call_count, 1)


if __name__ == "__main__":
    unittest.main()
