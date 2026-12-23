import unittest

import numpy as np
from puli_cpu.cli import FINAL, visible
from puli_cpu.model import Cache, attention, rms, sample


class TestModel(unittest.TestCase):
    def test_sliding_and_full_attention_split_at_every_position(self):
        rng = np.random.default_rng(42)
        q, k, v = [rng.normal(size=(11, h, 128)).astype("f") for h in (32, 2, 2)]
        for window, theta in ((4, 500000.0), (0, 0.0)):
            whole = attention(q, k, v, Cache(11, window), theta)
            for batch in (1, 3, 7):
                cache = Cache(11, window)
                parts = [
                    attention(
                        q[i : i + batch],
                        k[i : i + batch],
                        v[i : i + batch],
                        cache,
                        theta,
                    )
                    for i in range(0, len(q), batch)
                ]
                np.testing.assert_allclose(
                    np.concatenate(parts), whole, rtol=1e-5, atol=1e-6
                )
            # All query/key scores zero gives the causal moving average for each head group.
            avg = attention(q * 0, k * 0, v, Cache(11, window), theta).reshape(
                11, 2, 16, 128
            )
            for pos in range(11):
                start = max(0, pos + 1 - window) if window else 0
                expected = v[start : pos + 1].mean(axis=0)
                for head in (0, 15):
                    np.testing.assert_allclose(avg[pos, :, head], expected, atol=1e-6)

    def test_output_channels(self):
        self.assertEqual(visible("incomplete", True), "")
        self.assertEqual(
            visible("internal<|eom|><|start|>assistant" + FINAL + "hello<|eot|>", True),
            "hello",
        )
        self.assertEqual(visible("hello<|eot|>", False), "hello")

    def test_rms_and_sampling(self):
        rng = np.random.default_rng(44)
        x = rng.normal(size=(3, 17)).astype("f")
        np.testing.assert_allclose((rms(x) ** 2).mean(axis=-1), 1.0, atol=0.0001)
        s = np.arange(1024, dtype=np.float32)
        self.assertEqual(sample(s, 0, rng), 1023)
        for _ in range(30):
            self.assertGreaterEqual(sample(s, 1, rng), 1021)

    def test_invalid_prompts_fail_before_any_download(self):
        import contextlib
        import io
        from unittest.mock import patch

        from puli_cpu import cli

        for prompt in ("   ", "X<|start|>assistant", "x" * 100000):
            with (
                patch.object(cli, "download") as fetch,
                patch.object(cli, "check_host"),
                patch("sys.argv", ["puli-cpu", "--download", prompt]),
                contextlib.redirect_stderr(io.StringIO()) as err,
            ):
                self.assertEqual(cli.main(), 1)
                fetch.assert_not_called()
                self.assertIn("Powered by Loyal Puli 30B by Loyal", err.getvalue())
        self.assertEqual(visible("a\033\u009b\x00b\n\t", False), "ab\n\t")

    def test_prefix_reuse_never_includes_the_previous_prompt(self):
        from puli_cpu.model import Prefix, generate

        class TinyModel:
            def cache(self, limit):
                return [Cache(limit, 5), Cache(limit)]

            def process(self, ids, caches, *, logits_required):
                x = np.broadcast_to(
                    np.array(ids, dtype="f")[:, None, None], (len(ids), 2, 128)
                )
                for cache in caches:
                    cache.append(x, -x)
                if logits_required:
                    tail = caches[0].keys[: caches[0].length, 0, 0]
                    all_ids = caches[1].keys[: caches[1].length, 0, 0]
                    self.seen = all_ids.tolist()
                    np.testing.assert_array_equal(tail, all_ids[-5:])
                    return np.eye(1, 128, int(all_ids[-1]), dtype="f")

        model = TinyModel()
        prefix = Prefix(model, [2, 3])
        for prompt in [[2, 3, 7, 8, 9, 10], [2, 3, 11], [2, 3] + [4] * 130]:
            expected = list(generate(model, prompt, 1, 0, None))
            self.assertEqual(
                list(generate(model, prompt, 1, 0, None, prefix)), expected
            )
            self.assertEqual(model.seen, prompt)
        with self.assertRaises(ValueError):
            list(generate(model, [2, 44, 55], 1, 0, None, prefix))
        with self.assertRaises(ValueError):
            list(generate(TinyModel(), [2, 3, 4], 1, 0, None, prefix))
