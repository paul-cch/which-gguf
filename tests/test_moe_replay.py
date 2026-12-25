"""Pin every expert recording and check both offline exports."""

import hashlib
import json
import re
import struct
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "tools/moe/replay"
sys.path.insert(0, str(HERE))
import make_trace
import page


class ReplayBundle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.info = json.loads((HERE / "measurements.json").read_bytes())
        cls.samples = page.read()

    def test_lossless(self):
        self.assertEqual(len(self.samples), 6)
        for sample in self.info["examples"]:
            trace = self.samples[sample["id"]]
            self.assertEqual(len(trace), sample["bytes"])
            self.assertEqual(hashlib.sha256(trace).hexdigest(), sample["sha256"])
            packed = page.pack(sample, trace)
            self.assertEqual(page.expand(packed), trace)
            damaged = bytearray(page.dec(packed["ids"]))
            damaged[-1] ^= 1
            packed["ids"] = page.b64(damaged)
            with self.assertRaisesRegex(ValueError, "Changed example"):
                page.expand(packed)
        self.assertEqual(
            page.encode(self.info, self.samples),
            (page.PAGE / "samples.js").read_bytes(),
        )

    def test_prevent_wrong_layer_or_expert(self):
        for name, pos in (("inkling", 400), ("qwen4", 416)):
            for kind in ("map", "tides"):
                trace = self.samples[f"{name}-{kind}"]
                head, records = trace[:pos], trace[pos:]
                self.assertEqual(make_trace.combine(head, records, name, 256), trace)
                with self.assertRaisesRegex(ValueError, "number"):
                    make_trace.inspect(records[:-44], name, 256)
                changed = bytearray(records)
                changed[12:16] = changed[16:20]
                with self.assertRaisesRegex(ValueError, "expert"):
                    make_trace.inspect(changed, name, 256)
                changed = bytearray(records)
                struct.pack_into("<I", changed, 0, 3)
                with self.assertRaisesRegex(ValueError, "order"):
                    make_trace.inspect(changed, name, 256)
                bad = bytearray(head)
                bad[-8] ^= 1
                with self.assertRaisesRegex(ValueError, "tensor"):
                    make_trace.normalize(bad, name)

    def test_normalization_keeps_the_layout(self):
        for name, pos in (("inkling", 400), ("qwen4", 416)):
            head = self.samples[f"{name}-map"][:pos]
            var = bytearray(head)
            offset = 28 + 4 * len(make_trace.SPECS[name][3][0][0])
            struct.pack_into("<dd", var, offset, 8734812, 8734812)
            self.assertEqual(make_trace.normalize(var, name), head)
            struct.pack_into("<d", var, offset, 100000)
            with self.assertRaisesRegex(ValueError, "split"):
                make_trace.normalize(var, name)

    def test_standalone_exports(self):
        text = page.offline().decode()
        cjs = page.cli().decode()
        self.assertIn("connect-src 'none'", text)
        self.assertNotIn("unsafe-inline", text)
        self.assertNotIn("<script defer", text)
        self.assertNotIn("require('../", cjs)
        self.assertIn("The ggml authors", cjs)
        self.assertIn("The ggml authors", text)
        for tag in ("script", "style"):
            (content,) = re.findall(f"<{tag}>(.*?)</{tag}>", text, re.DOTALL)
            self.assertIn(page.pin(content), text)
        self.assertEqual(text.count("const CACHE_EXAMPLES="), 1)
        self.assertEqual(cjs.count("const CACHE_EXAMPLES="), 1)


if __name__ == "__main__":
    unittest.main()
