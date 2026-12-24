"""Mac CLI results use the same reference fields and thresholds as the picker."""
import io
import json
import unittest
from contextlib import redirect_stdout

import which_gguf


def query(memory=32, *, ctx="32k", kv="q8_0"):
    with redirect_stdout(io.StringIO()) as output:
        status = which_gguf.main([
            "ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF", "--quant", "MXFP4",
            "--device", "mac", "--context", ctx, "--memory", str(memory),
            "--kv", kv, "--check", "--pinned", "--json", "--offline",
        ])
    assert status == 0
    return json.loads(output.getvalue())[0]


class MetalTest(unittest.TestCase):
    def test_pool_and_rounding(self):
        item = query()
        self.assertEqual(item["reference"], "Apple M3")
        self.assertGreater(item["total_bytes"], item["plan_bytes"])
        self.assertLessEqual(item["total_bytes"] - item["plan_bytes"], 2**21)
        self.assertEqual(item["plan_minus_chat_bytes"], item["plan_bytes"] - item["chat_bytes"])
        self.assertEqual(item["llama_build"], 13638)
        self.assertEqual(item["reserve"], 4)
        self.assertEqual(item["metal_bytes"], 50444 << 20)
        self.assertEqual(item["host_bytes"], 844 << 20)
        self.assertEqual(item["total_bytes"], 51290 << 20)
        self.assertEqual(item["rounding_bytes"], 3 << 20)
        self.assertEqual(item["status"], "over")
        self.assertEqual(item["spare_bytes"], (28 << 30) - (51290 << 20))
        self.assertIsNone(item["command"])
        self.assertIsNone(item["longest_fit_tokens"])
        self.assertEqual(item["total_bytes_by_cache"]["f16"], query(kv="f16")["total_bytes"])
        self.assertEqual(item["total_bytes_by_cache"]["q4_0"], query(kv="q4_0")["total_bytes"])

    def test_boundary_and_context(self):
        self.assertEqual(query(54)["status"], "over")
        result = query(54.25)
        self.assertEqual(result["status"], "tight")
        self.assertIn(result["revision"], result["command"])
        self.assertIn("-ngl all -dev MTL0 -t 2", result["command"])
        self.assertIn("device=mac", result["url"])
        ctx = result["longest_fit_tokens"]
        self.assertGreaterEqual(ctx, 32768)
        self.assertGreaterEqual(query(54.25, ctx=str(ctx))["spare_bytes"], 0)
        if ctx < 262144:
            self.assertLess(query(54.25, ctx=str(2 * ctx))["spare_bytes"], 0)
        self.assertEqual(query(55)["status"], "fits")

    def test_partial_download_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "does not match"):
            which_gguf.verified(b'{"schema":1}', which_gguf.METAL_SHA)
