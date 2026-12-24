"""Check the large-model runner with synthetic logs. No model or network required."""

import argparse
import contextlib
import io
import itertools
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.cache_study import large as lab


def synthetic(k, v, size):
    return f"""llama_context: n_seq_max = 1
llama_context: n_ctx = 2048
llama_context: n_batch = 512
llama_context: n_ubatch = 128
llama_context: flash_attn = enabled
n_threads = 4 (n_threads_batch = 4)
llama_kv_cache: CPU KV buffer size = {size - 1.25:.2f} MiB
llama_kv_cache: size = {size - 1.25:.2f} MiB (2048 cells), K ({k}): {size - 2.25:.2f} MiB, V ({v}): 1.00 MiB
init_rotation: CPU rotation buffer size = 0.25 MiB
llama_memory_recurrent: CPU RS buffer size = 1.00 MiB
calculating perplexity over 4 chunks, n_ctx=2048, batch_size=512, n_seq=1
[1]10.3400,[2]13.9400,[3]14.2709,[4]12.4789,
Final estimate: PPL = 12.4789 +/- 0.78435
llama_perf_context_print: prompt eval time =  176238.12 ms / 8192 tokens
"""


class Study(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.addCleanup(os.umask, os.umask(0o077))
        folder = Path(work.name)
        self.args = argparse.Namespace(
            out=folder / "test",
            glimmer=folder / "glimmer.gguf",
            qwen4=folder / "qwen4.gguf",
            text=folder / "wiki.test.raw",
            runtime=folder,
            min_free_gib=0,
            min_ram_mib=0,
            stop_at=0,
            resume=False,
            check=False,
        )

    def test_schedule(self):
        self.assertEqual(len(lab.TESTS), 18)
        self.assertEqual(
            set(lab.TESTS),
            set(
                itertools.product(
                    lab.SPEC["models"], lab.kv_check.TYPES, lab.kv_check.TYPES
                )
            ),
        )
        self.assertEqual(lab.PREDICTIONS * len(lab.TESTS), 73656)
        self.assertEqual(
            [x[0] for x in lab.TESTS],
            ["glimmer"] * 5 + ["qwen4"] * 5 + ["glimmer"] * 4 + ["qwen4"] * 4,
        )
        self.args.out.mkdir()
        self.assertIsNone(lab.space_problem(self.args))
        self.args.stop_at = 1
        self.assertEqual(lab.space_problem(self.args), "time")
        self.args.min_free_gib = 10**10
        self.assertEqual(lab.space_problem(self.args), "disk")

    def test_runtime_checks(self):
        def read(log):
            return lab.reading(log, "qwen4", "q8_0", "q4_0")

        log = synthetic("q8_0", "q4_0", 89.8125)
        self.assertEqual(read(log)["context_bytes"], int(89.8125 * 2**20))
        for invalid in (
            log.replace("8192 tokens", "6144 tokens"),
            log.replace("0.25 MiB", "1.25 MiB"),
            log + "CPU_REPACK model buffer",
            log + "LLAMA_ATTN_ROT_DISABLE",
            log.replace("V (q4_0)", "V (q8_0)"),
        ):
            with self.assertRaises(ValueError):
                read(invalid)

    def fake(self, args, cmd, env, log, locks):
        self.assertIn("--no-repack", cmd)
        self.assertTrue(locks)
        name = "glimmer" if args.glimmer in cmd else "qwen4"
        k, v = cmd[-3], cmd[-1]
        ctx = lab.SPEC["models"][name]["context_bytes"][k if k == v else f"{k}:{v}"]
        with log.open("x") as f:
            f.write(synthetic(k, v, ctx / 2**20))
        return {
            "exit": 0,
            "log_sha256": lab.digest(log),
            "seconds": 0.1,
            "peak_kib": 2,
            "stop": None,
        }

    def simulate(self, measure):
        with (
            patch.object(lab, "measure", side_effect=measure) as calls,
            patch.object(lab, "verify_files", return_value=([], [])),
            patch.object(lab, "environment", return_value={}),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            result = lab.run(self.args)
        return calls.call_count, result

    def test_verify_once_and_reject_tampering(self):
        n, report = self.simulate(self.fake)
        self.assertEqual(n, 18)
        self.assertFalse(report["omitted"])
        self.assertTrue(all(x["status"] == "ok" for x in report["results"]))
        self.assertNotIn(str(self.args.out.parent), json.dumps(report))
        self.args.resume = True
        with self.assertRaises(ValueError):
            self.simulate(self.fake)
        self.args.check, self.args.resume = True, False
        self.assertEqual(self.simulate(self.fail), (0, report))
        log = next(self.args.out.glob("*.log"))
        with log.open("a") as f:
            f.write("tampered")
        with self.assertRaises(ValueError):
            self.simulate(self.fail)

    def test_interruption_preserves_evidence(self):
        def stop(*args):
            log = args[3]
            log.write_bytes(b"partial output")
            return {
                "exit": -9,
                "log_sha256": lab.digest(log),
                "seconds": 0.1,
                "peak_kib": 2,
                "stop": "memory",
            }

        n, report = self.simulate(stop)
        self.assertEqual(n, 1)
        self.assertEqual(len(report["omitted"]), 17)
        self.assertEqual(report["results"][0]["status"], "memory")
        self.args.check = True
        self.assertEqual(self.simulate(self.fail), (0, report))

    def test_resume_only_missing_cases(self):
        def interrupt(*args):
            if args[3].name.startswith("04-"):
                raise InterruptedError
            return self.fake(*args)

        with self.assertRaises(InterruptedError):
            self.simulate(interrupt)
        self.args.resume = True
        self.assertEqual(self.simulate(self.fake)[0], 15)


if __name__ == "__main__":
    unittest.main()
