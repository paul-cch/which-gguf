"""Exercise the balanced comparison and interrupted runs without any model files."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import contextmanager, redirect_stdout
from io import StringIO
from itertools import pairwise
from pathlib import Path
from unittest.mock import patch

if sys.platform == "linux" and sys.version_info >= (3, 11):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/mtp"))
    import bench


@unittest.skipUnless(
    sys.platform == "linux" and sys.version_info >= (3, 11),
    "The standalone benchmark requires Linux and Python 3.11",
)
class BenchmarkTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "results"
        self.calls = []
        self.requests = []

    @contextmanager
    def server(self, binary, target, ctx, kv, limit, draft, threads):
        self.calls.append((target, limit, draft))
        self.assertEqual((ctx, kv, threads), (2048, "f16", 4))
        yield limit, 0, None

    def request(self, limit, pid, prompt, length):
        self.requests.append(length)
        # Exact decode ratios of 1, 2, 3 and 5, plus one changed output for limit 4.
        changed = limit == 4 and prompt == bench.PROMPTS[0][1]
        return {
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "prompt_n": 12,
            "cache_n": 0,
            "generated": length,
            "draft": limit * 10,
            "accepted": limit * 8,
            "stop": "limit",
            "peak_kib": 1000 + limit,
            "tokens_sha256": ("f" if changed else "a") * 64,
            "prompt_ms": 5,
            "decode_ms": 6300 / (1 + limit),
            "request_ms": 6310 / (1 + limit) + 10,
        }, ""

    def test_loyal_full_design_and_matched_subset(self):
        args = type(
            "Args",
            (),
            dict(
                plain="base",
                embedded="joined",
                draft="other",
                threads=4,
                server="server",
                out=self.root,
            ),
        )()
        config = {"modes": bench.CONDITIONS, "quick": False}
        with (
            patch.object(bench, "serve", self.server),
            patch.object(bench, "complete", self.request),
            redirect_stdout(StringIO()),
        ):
            rows = bench.collect(args, config)
        self.assertEqual(len(self.calls), 50)
        self.assertEqual(self.requests, [12, 64, 64] * 50)
        self.assertEqual(
            Counter(self.calls),
            {
                ("base", 0, None): 10,
                ("base", 2, "other"): 10,
                ("joined", 1, None): 10,
                ("joined", 2, None): 10,
                ("joined", 4, None): 10,
            },
        )
        design = bench.design(bench.CONDITIONS, False)
        transitions = Counter(edge for order, _ in design for edge in pairwise(order))
        self.assertEqual(len(transitions), 20)
        self.assertEqual(set(transitions.values()), {2})
        self.assertEqual(len(rows), 100)
        self.assertEqual(
            len({(r["mode"], r["prompt"], r["position"]) for r in rows}), 100
        )
        modes = bench.summary(rows, config)["modes"]
        self.assertEqual(modes["off"]["decode_tps"], 10)
        self.assertEqual(modes["embedded-2"]["median_decode_ratio"], 3)
        self.assertEqual(modes["embedded-2"]["acceptance"], 0.8)
        self.assertEqual(modes["embedded-4"]["matched_prompts"], 9)
        self.assertEqual(modes["embedded-4"]["identical"], 18)
        self.assertEqual(modes["embedded-4"]["matched_median_decode_ratio"], 5)
        with self.assertRaisesRegex(ValueError, "Incomplete design"):
            bench.summary(rows[:-1], config)
        rows[-1]["prompt_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Different prompts"):
            bench.summary(rows, config)

    def test_resume_skips_only_matching_checkpoints(self):
        binary = self.root / "server"
        model = self.root / "model.gguf"
        binary.write_bytes(b"server")
        model.write_bytes(b"gguf")
        args = [
            "bench",
            "--quick",
            "--server",
            str(binary),
            "--embedded",
            str(model),
            "--out",
            str(self.out),
        ]

        def run(*extra):
            with (
                patch.object(sys, "argv", [*args, *extra]),
                patch.object(bench, "serve", self.server),
                patch.object(bench, "complete", self.request),
                patch.object(bench.os, "umask"),
                redirect_stdout(StringIO()),
            ):
                bench.main()

        run()
        expected = (self.out / "results.json").read_bytes()
        self.assertEqual(len(self.calls), 4)
        run("--resume")
        self.assertEqual(len(self.calls), 4)
        (self.out / "r01-s3-p2.json").unlink()
        run("--resume")
        self.assertEqual(len(self.calls), 5)
        self.assertEqual(self.requests[12:], [12, 64])
        self.assertEqual((self.out / "results.json").read_bytes(), expected)
        with self.assertRaisesRegex(ValueError, "Different run settings"):
            run("--resume", "--threads", "2")
        file = self.out / "r01-s1-p1.json"
        bad = json.loads(file.read_bytes())
        bad["prompt"] = 1
        file.write_text(json.dumps(bad))
        with self.assertRaisesRegex(ValueError, "Mismatched checkpoint"):
            run("--resume")
        self.assertEqual(len(self.calls), 5)

    def test_shards_require_complete_input_in_order(self):
        one, two = [self.root / f"A-{i:05d}-of-00002.gguf" for i in (1, 2)]
        one.write_bytes(b"a")
        with self.assertRaises(FileNotFoundError):
            bench.inputs(one)
        two.write_bytes(b"b")
        with self.assertRaisesRegex(ValueError, "first shard"):
            bench.inputs(two)
        self.assertEqual(bench.inputs(one), [bench.digest(one), bench.digest(two)])
