"""Regression cases for the two different Puli prompt formats and manifests."""

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from puli_cpu import cli, files
from puli_cpu.model import Prefix


class TestRelease(unittest.TestCase):
    def test_select_release_before_downloading(self):
        self.assertNotEqual(files.default_folder(), files.default_folder(release="1.5"))
        with (
            tempfile.TemporaryDirectory() as td,
            patch("huggingface_hub.snapshot_download") as fetch,
        ):
            files.download(Path(td), release="1.5")
            self.assertEqual(fetch.call_args.args[0], "LoyalAI/Loyal-Puli-1.5-30B")
            self.assertEqual(fetch.call_args.kwargs["revision"], files.PULI_15.revision)
            self.assertIs(fetch.call_args.kwargs["token"], False)
            allowed = fetch.call_args.kwargs["allow_patterns"]
            self.assertEqual(len(set(allowed)), 64)
            self.assertFalse(any(".py" in item or "*" in item for item in allowed))
            with self.assertRaises(ValueError):
                files.download(Path(td), release="1.5", mapped=True)
            fetch.assert_called_once()

    def test_release_credit_and_mismatch(self):
        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(
                sys,
                "argv",
                ["puli-cpu", "--release", "1.5", "--check", "--model-dir", td],
            ),
            contextlib.redirect_stderr(io.StringIO()) as err,
            patch.object(cli, "check_host"),
            patch.object(cli, "download") as fetch,
        ):
            self.assertEqual(cli.main(), 1)
            self.assertIn("Powered by Loyal Puli 1.5 by Loyal", err.getvalue())
            self.assertIn("Missing LICENSE-NAL.txt", err.getvalue())
            fetch.assert_not_called()

    def test_generation_tag_and_effort(self):
        with tempfile.TemporaryDirectory() as td, patch("tokenizers.Tokenizer") as fake:
            path = Path(td)
            (path / "chat_template.jinja").write_text(
                "{{ current_date }} {{ reasoning_effort }} {% generation %}ok{% endgeneration %}<|start|>assistant"
            )
            p = cli.Prompts(path, "high", "1.5", current_date="2026-12-24")
            self.assertEqual(p.render("hi"), "2026-12-24 high ok<|start|>assistant")
            p = cli.Prompts(path, None, "1.5", current_date="2026-12-24")
            self.assertEqual(
                p.render("hi"), "2026-12-24 low ok<|start|>assistant" + cli.FINAL
            )
            self.assertEqual(fake.from_file.call_count, 2)

    def test_long_template_batches(self):
        class TinyModel:
            def cache(self, limit):
                self.length = limit
                self.steps = []
                return []

            def process(self, ids, caches, *, logits_required):
                self.steps.append((len(ids), logits_required))
                self.assert_ids = list(ids)

        model = TinyModel()
        prefix = Prefix(model, list(range(149)))
        self.assertEqual(len(prefix.ids), 149)
        self.assertEqual(model.steps, [(128, False), (21, False)])
        self.assertEqual(model.assert_ids, list(range(128, 149)))
        with self.assertRaises(ValueError):
            Prefix(model, list(range(513)))
