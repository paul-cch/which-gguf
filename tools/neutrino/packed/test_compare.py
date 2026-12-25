"""Synthetic comparisons and malformed frames. No model or external packages."""

from __future__ import annotations

import copy
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare as c

p = c.runner


def result(engine, mode, seconds=1.0):
    def row(key):
        return {
            "case": key,
            "prompt_tokens": c.LENGTHS[key],
            "predictions": [
                {
                    "index": i,
                    "greedy": i,
                    "stop": i == 2,
                    "elapsed": seconds * (i + 1),
                    "cpu": 2 * seconds,
                    "logits_sha256": str(i) * 64,
                }
                for i in range(3)
            ],
        }

    return {
        "model_sha256": p.MODEL,
        "credit": p.CREDIT,
        "model": "Neutrino-2 by Fermion Research",
        "binary_sha256": "b" * 64,
        "engine_sha256": ("a" if engine == "avx2" else "0") * 64,
        "mode": mode,
        "threads": 4,
        "format": "Trellis",
        "input_sha256": p.SAMPLES[mode],
        "cases": [row(k) for k in p.CASES[mode]],
    }


class Profiles(unittest.TestCase):
    def test_comparison_checks_scores_even_if_answer_is_identical(self):
        ref, opt = (result(engine, "full") for engine in c.ENGINES)
        self.assertEqual(len(c.pair(ref, opt, "full")), 8)
        altered = copy.deepcopy(opt)
        altered["cases"][5]["predictions"][1]["logits_sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "spanish"):
            c.pair(ref, altered, "full")
        for field, value in (
            ("engine_sha256", ref["engine_sha256"]),
            ("threads", 1),
            ("input_sha256", "f" * 64),
        ):
            with self.assertRaises(ValueError):
                c.pair(ref, {**opt, field: value}, "full")

    def test_malformed_steps(self):
        for field, value in (
            ("index", 6),
            ("greedy", -1),
            ("stop", True),
            ("cpu", float("inf")),
            ("elapsed", 0.0),
        ):
            doc = result("avx2", "short")
            doc["cases"][0]["predictions"][0][field] = value
            with self.assertRaises(ValueError):
                c.signature(doc, "short")
        doc = result("avx2", "short")
        doc["cases"][0]["predictions"].pop()
        with self.assertRaises(ValueError):
            c.signature(doc, "short")

    def test_timing_excludes_first_token_and_full_pass(self):
        with tempfile.TemporaryDirectory() as root:
            d = Path(root)
            for i, (name, engine, mode) in enumerate(c.JOBS):
                base = [700, 4, 1, 7, 2][i // 2]
                doc = result(engine, mode, base * (2 if engine == "reference" else 1))
                doc["cases"][0]["predictions"][1]["elapsed"] = 1000.0
                (d / name).write_text(json.dumps(doc))
            summary = c.summary(d)
            self.assertEqual(summary["paired_steps"], 3 * (8 + 2 * 4))
            self.assertEqual(summary["compared_logits"], 48 * 200058)
            self.assertEqual(summary["decode_steps"], 2)
            self.assertEqual(summary["median_seconds"]["prefill_elapsed"]["avx2"], 3)
            self.assertEqual(
                summary["median_seconds"]["decode_elapsed"],
                {"avx2": 15, "reference": 30, "ratio": 2},
            )
            last = d / c.JOBS[-1][0]
            doc = c.read(last)
            doc["cases"][1]["predictions"][0]["greedy"] = 8
            last.write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError, "moon"):
                c.summary(d)

    def test_binary_frame_integrity(self):
        with patch.object(p, "N", 3):
            import struct

            raw = struct.pack("<3f", 1.0, 2.0, -1.0)
            valid = p.INFO.pack(0, 0, 1, 3, 1, 1, 0.1, 0.1) + raw
            with patch.object(sys, "stderr", io.StringIO()):
                rows = p.collect(io.BytesIO(valid), [b"1 1 4"], "short")
                self.assertEqual(rows[0]["predictions"][0]["greedy"], 1)
                for data in (
                    valid[:-1],
                    valid + b"\x00",
                    valid[:2],
                    p.INFO.pack(0, 0, 1, 3, 0, 1, 0.1, 0.1) + raw,
                    valid[:-12] + struct.pack("<3f", 0.0, 2.0, float("nan")),
                ):
                    with self.assertRaises(ValueError):
                        p.collect(io.BytesIO(data), [b"1 1 4"], "short")


if __name__ == "__main__":
    unittest.main()
