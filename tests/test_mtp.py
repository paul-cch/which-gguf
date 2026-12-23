"""Public CLI regression cases from the no-allocation server plans."""

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout

from which_gguf import main


def query(*args):
    with redirect_stdout(io.StringIO()) as output:
        status = main([*args, "--offline", "--json"])
    assert status == 0
    return json.loads(output.getvalue())


class MTPTest(unittest.TestCase):
    def test_server_uses_unrepacked_weights(self):
        args = [
            "unsloth/gemma-4-12b-it-GGUF",
            "--check",
            "--quant",
            "UD-Q2_K_XL",
            "-m",
            "24",
        ]
        (plain,) = query(*args)
        planned = query(*args, "--mtp", "--all")
        self.assertTrue(planned)
        for row in planned:
            target = row["model_bytes"] - row["mtp_weights_bytes"]
            self.assertEqual(target, 4645595648)
            self.assertEqual(plain["model_bytes"] - target, 566231040)
            self.assertEqual(
                row["total_bytes"] - row["mtp_off_bytes"], row["mtp_delta_bytes"]
            )
            self.assertIn("--no-repack", row["command"])

    def test_existing_file_and_over_budget(self):
        scope = ["ggml-org/Qwen3.5-0.8B-GGUF", "--mtp", "--check", "-m", "2"]
        self.assertEqual(query(*scope, "--quant", "Q4_0"), [])
        (r,) = query(*scope, "--quant", "Q8_0")
        self.assertEqual(r["status"], "over")
        self.assertIsNone(r["command"])
        self.assertEqual(r["mtp_delta_bytes"], 89953088)
        (r,) = query(*scope, "--quant", "Q8_0", "--reserve", "0.75")
        self.assertEqual(r["total_bytes"], 1337362560)
        self.assertNotIn(" -md ", r["command"])
        self.assertIn("--spec-draft-n-max 2", r["command"])
        # The ordinary CLI at this memory budget has a larger output buffer.
        # Its total should not filter out the smaller one-slot server plan.
        results = query(
            scope[0], "--quant", "Q8_0", "--reserve", "0.75", "-m", "2", "--mtp"
        )
        self.assertEqual(len(results), 1)
        self.assertIsNone(r["draft"])

    def test_three_distinct_drafts_and_one_exact_pinned_selection(self):
        args = [
            "ggml-org/gemma-4-E2B-it-GGUF",
            "--check",
            "--quant",
            "Q4_0",
            "-m",
            "12",
        ]
        rows = query(*args, "--all", "--mtp")
        self.assertEqual(len(rows), 3)
        self.assertEqual(
            [r["mtp_delta_bytes"] for r in rows], [43583616, 82184320, 154560640]
        )
        self.assertEqual(
            [r["total_bytes"] for r in rows], [3108071712, 3146672416, 3219048736]
        )
        for r in rows:
            self.assertEqual(
                r["total_bytes"],
                r["model_bytes"] + r["context_bytes"] + r["compute_bytes"],
            )
            self.assertIn(" -md ", r["command"])
            self.assertIn(r["revision"], r["command"])
            self.assertIn(r["draft"]["path"], r["command"])
            self.assertIn("mtp/index.html#", r["url"])
            self.assertIn("--no-repack", r["command"])
            self.assertEqual(r["longest_fit_tokens"], 131072)
        (one,) = query(
            *args, "--draft-file", rows[1]["draft"]["sha256"], "--draft-max", "4"
        )
        self.assertEqual(one["draft"], rows[1]["draft"])
        self.assertIn("--spec-draft-n-max 4", one["command"])
        self.assertFalse(query(*args, "--draft-file", "unlisted-file.gguf"))

    def test_settings_are_cpu_text_only(self):
        for opts in (["--device", "gpu"], ["--vision"], ["--draft-max", "3"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["--memory", "16", "--mtp", "--offline", *opts])
