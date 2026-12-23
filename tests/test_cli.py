"""Exercise exact over-budget diagnostics independently of the search ordering."""

import io
import json
import unittest
from contextlib import redirect_stdout

from which_gguf import main


def query(*args):
    with redirect_stdout(io.StringIO()) as output:
        status = main([*args, "--offline", "--json"])
    assert status == 0
    return json.loads(output.getvalue())


class CliTest(unittest.TestCase):
    def test_change_only_cache(self):
        args = ["unsloth/Qwen3-4B-Instruct-2507-GGUF", "--quant", "Q4_K_M", "--context", "128k",
                "--memory", "16", "--reserve", "3"]
        self.assertEqual(query(*args), [])
        (big,) = query(*args, "--check")
        (small,) = query(*args, "--check", "--kv", "q8_0", "--pinned")
        self.assertEqual(big["status"], "over")
        self.assertLess(big["spare_bytes"], 0)
        self.assertIsNone(big["command"])
        self.assertEqual(big["longest_fit_tokens"], 65536)
        self.assertEqual(big["context_bytes"], 18 * 2**30)
        self.assertEqual(big["total_bytes_by_cache"]["q8_0"], small["total_bytes"])
        self.assertEqual(small["status"], "fits")
        self.assertEqual(small["files"], big["files"])
        self.assertEqual(small["longest_fit_tokens"], 131072)
        self.assertIn(small["revision"], small["command"])
        self.assertIn("-ctv q8_0", small["command"])

    def test_exact_repository_and_shard_list(self):
        args = ["--memory", "48", "--quant", "UD-Q4_K_M", "--pinned", "--check"]
        self.assertEqual(query("unsloth/Qwen4-35B", *args), [])
        (result,) = query("unsloth/Qwen4-35B-A3B-GGUF", *args)
        self.assertEqual(len(result["files"]), 2)
        self.assertEqual(sum(f["bytes"] for f in result["files"]), result["file_bytes"])
        self.assertEqual(
            result["model_bytes"] + result["context_bytes"] + result["compute_bytes"],
            result["total_bytes"],
        )
        for f in result["files"]:
            self.assertIn(f["path"], result["command"])

    def test_paired_vision_plans(self):
        args = ["unsloth/Qwen4-35B-A3B-GGUF", "--check", "--vision", "--quant", "UD-Q3_K_XL",
                "--memory", "32", "--reserve", "2"]
        plans = query(*args, "--all")
        self.assertEqual(len(plans), 5)
        first, second = plans[:2]
        self.assertEqual(query(*args), [first])
        self.assertEqual(first["total_bytes"], 32181144608)
        self.assertEqual(first["status"], "tight")
        self.assertEqual(second["status"], "over")
        self.assertIsNone(second["command"])
        self.assertIn(first["projector"]["revision"], first["command"])
        self.assertIn("vision.html#", first["url"])
        self.assertEqual(query(*args, "--projector", "unknown"), [])
        selected, = query(*args, "--projector", second["projector"]["sha256"], "--image-max-tokens", "256")
        self.assertEqual(selected["status"], "tight")
        self.assertIn(" --image-max-tokens 256 ", selected["command"])
        self.assertEqual(selected["file_bytes"], sum(f["bytes"] for f in selected["files"])
                         + selected["projector"]["bytes"])
        self.assertEqual(selected["total_bytes_by_cache"]["f16"], selected["total_bytes"])

    def test_gemma_vision_includes_batch_adjustment(self):
        rows = query("unsloth/gemma-4-26B-A4B-it-GGUF", "--memory", "64", "--vision",
                     "--image-max-tokens", "1024", "--limit", "3", "--all")
        self.assertEqual(len(rows), 3)
        for row in rows:
            self.assertIn(" -b 1024 -ub 1024 ", row["command"])
            self.assertGreater(row["vision_delta_bytes"], row["projector_bytes"])
            self.assertEqual(row["total_bytes"], row["text_only_bytes"] + row["vision_delta_bytes"])
