"""Offline lookups, exact alignment, and local launch commands."""

import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import which_gguf_context as ctx
from tools.context_bundle import build as build_bundle

GLIMMER = "unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-IQ3_XXS"
QWEN = "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M"


class ContextTest(unittest.TestCase):
    def invoke(self, model, *args):
        with (
            patch.object(ctx.plans, "urlopen", side_effect=AssertionError),
            redirect_stdout(io.StringIO()) as out,
            redirect_stderr(io.StringIO()) as err,
        ):
            status = ctx.main([model, "--offline", *args])
        return status, out.getvalue(), err.getvalue()

    def test_longest_for_each_pair(self):
        code, raw, err = self.invoke(GLIMMER, "-m", "16", "--json")
        self.assertEqual((code, err), (0, ""))
        result = json.loads(raw)
        self.assertEqual(len(result["results"]), 9)
        self.assertEqual(result["grid_max_tokens"], 262144)
        self.assertEqual(result["file_limit_tokens"], 1048576)
        self.assertEqual(result["results"][0]["max_tokens"], 51968)
        self.assertNotIn("ctx", parse_qs(urlsplit(result["url"]).fragment))
        for row in result["results"]:
            self.assertTrue(row["fits"])
            self.assertEqual(row["max_tokens"], row["context_tokens"])
            self.assertEqual(
                row["total_bytes"],
                result["model_bytes"]
                + row["context_bytes"]
                + row["compute_bytes"]
                + row["output_bytes"],
            )
            self.assertEqual(
                result["available_bytes"], row["total_bytes"] + row["spare_bytes"]
            )
            self.assertIn(f" -c {row['context_tokens']} ", row["command"])

    def test_rounding_and_mode(self):
        for mode, ram, maximum, total, cmd in (
            ("chat", "16", 133376, 13238286112, "llama-cli"),
            ("batch", "20", 11008, 16310264832, "llama-perplexity"),
        ):
            args = ["-m", ram, "--kv", "q8_0:q4_0", "--mode", mode, "-c", "6321"]
            code, raw, err = self.invoke(GLIMMER, *args, "--json")
            self.assertEqual(code, 0, err)
            result = json.loads(raw)
            (row,) = result["results"]
            self.assertEqual(result["requested_tokens"], 6321)
            self.assertEqual(row["context_tokens"], 6400)
            self.assertEqual(row["slope_interval"], [6400, 6656])
            self.assertEqual(row["context_bytes_per_token"], 5408)
            self.assertEqual(result["vocab_tokens"], 202048)
            self.assertEqual(
                row["output_bytes"], 808192 * (512 if mode == "batch" else 1)
            )
            self.assertEqual(
                row["min_corpus_tokens"], 12800 if mode == "batch" else None
            )
            self.assertEqual(
                row["copied_logits_bytes"], 2586214400 if mode == "batch" else 0
            )
            self.assertEqual(
                row["logits_capacity_bytes"], 2 * row["copied_logits_bytes"]
            )
            self.assertEqual(row["total_bytes"], total)
            self.assertEqual(row["max_tokens"], maximum)
            self.assertTrue(row["command"].startswith(cmd + " --offline"))
            self.assertEqual(
                self.invoke(GLIMMER, *args, "--command"), (0, row["command"] + "\n", "")
            )
            self.assertEqual(
                parse_qs(urlsplit(result["url"]).fragment)["ctx"], ["6400"]
            )

    def test_library_estimate_is_not_a_scoring_command(self):
        args = [GLIMMER, "-m", "16", "--kv", "q8_0:q4_0", "-c", "6400", "--mode"]
        for mode, expected, total, longest in (
            ("library", 0, 13310256128, 120832),
            ("batch", 1, 16310264832, None),
        ):
            code, raw, err = self.invoke(*args, mode, "--json")
            self.assertEqual(code, expected, err)
            (row,) = json.loads(raw)["results"]
            self.assertEqual(row["max_tokens"], longest)
            self.assertEqual(row["total_bytes"], total)
            self.assertIsNone(row["command"])
        with self.assertRaises(SystemExit) as exc:
            self.invoke(*args, "library", "--command")
        self.assertEqual(exc.exception.code, 2)
        code, raw, err = self.invoke(*args, "batch", "-m", "20")
        self.assertEqual(code, 0, err)
        self.assertIn("at least 12,800 tokens", raw)
        self.assertIn("llama-perplexity", raw)

    def test_over_budget_does_not_offer_a_command(self):
        args = [GLIMMER, "-m", "16", "--kv", "q8_0:q4_0", "-c", "133633"]
        code, raw, err = self.invoke(*args, "--json")
        self.assertEqual(code, 1, err)
        (row,) = json.loads(raw)["results"]
        self.assertEqual(row["max_tokens"], 133376)
        self.assertEqual(row["context_tokens"], 133888)
        self.assertLess(row["spare_bytes"], 0)
        self.assertIsNone(row["command"])
        self.assertEqual(self.invoke(*args, "--command"), (1, "", ""))
        code, raw, err = self.invoke(QWEN, "-m", "16", "--json")
        self.assertEqual(code, 1, err)
        self.assertTrue(
            all(
                r["max_tokens"] is None and r["command"] is None
                for r in json.loads(raw)["results"]
            )
        )

    def test_smaller_context_can_exceed_budget(self):
        args = [
            "unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-Q5_K_L",
            "-m",
            "22",
            "--kv",
            "q8_0",
            "--mode",
            "library",
        ]
        code, raw, err = self.invoke(*args, "-c", "64000", "--json")
        self.assertEqual(code, 1, err)
        (row,) = json.loads(raw)["results"]
        self.assertEqual(row["max_tokens"], 64256)
        self.assertEqual(row["spare_bytes"], -945664)
        self.assertTrue(row["noncontiguous_fit"])
        self.assertIsNone(row["command"])
        code, raw, err = self.invoke(*args, "--csv")
        self.assertEqual(code, 0, err)
        records = {
            int(r["context_tokens"]): r for r in csv.DictReader(io.StringIO(raw))
        }
        self.assertEqual(len(records), 1017)
        self.assertEqual(int(records[64256]["spare_bytes"]), 586240)
        self.assertEqual(int(records[64512]["spare_bytes"]), -1289728)

    def test_second_shard_uri_revision_and_limit(self):
        src, b = ctx.resolve(ctx.plans.load_index(offline=True), QWEN)
        file = b["files"][1]["path"]
        address = f"hf://models/{src['repo']}@{src['revision']}/{file}"
        url = f"https://huggingface.co/{src['repo']}/blob/main/{file}?download=true#ignored"
        expected = self.invoke(QWEN, "-m", "48", "--json")
        self.assertEqual(expected[0], 0, expected[2])
        for link in (url, address):
            self.assertEqual(self.invoke(link, "-m", "48", "--json"), expected)
        for link in [
            address.replace(src["revision"], "1" * 40),
            url.replace(".gguf", "-unknown.gguf"),
        ]:
            code, raw, err = self.invoke(link, "-m", "48", "--json")
            self.assertEqual((code, raw), (2, ""))
            self.assertNotIn("ignored", err)
        for opt in [("--kv", "q8_0:q4_0"), ("-c", "202753")]:
            code, raw, err = self.invoke(
                "unsloth/GLM-4.7-Flash-GGUF:UD-TQ1_0", "-m", "24", *opt
            )
            self.assertEqual((code, raw), (2, ""))
            self.assertTrue(err)

    def test_single_file_offline_command(self):
        args = [GLIMMER, "-m", "16", "--kv", "q8_0:q4_0", "-c", "6321", "--json"]
        expected = self.invoke(*args)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            bundle = folder / "offline calculator.pyz"
            build_bundle(bundle)

            def launch(path):
                result = subprocess.run(
                    [sys.executable, "-I", "-S", str(path), *args],
                    cwd=folder,
                    env={**os.environ, "XDG_CACHE_HOME": tmp},
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertFalse((folder / "which-gguf").exists())
                return result.returncode, result.stdout, result.stderr

            self.assertEqual(launch(bundle), expected)
            damaged = folder / "changed.pyz"
            with zipfile.ZipFile(bundle) as src, zipfile.ZipFile(damaged, "w") as dest:
                for name in src.namelist():
                    data = src.read(name)
                    if name == "docs/context-length/plans.json":
                        data += b" "
                    dest.writestr(name, data)
            status, out, err = launch(damaged)
            self.assertEqual((status, out), (2, ""))
            self.assertIn("does not match", err)

    def test_verified_download_cache(self):
        raw = b'{"schema":1,"value":"verified"}'
        sha = hashlib.sha256(raw).hexdigest()
        with (
            tempfile.TemporaryDirectory() as root,
            patch.dict(os.environ, {"XDG_CACHE_HOME": root}),
        ):

            def load(offline):
                return ctx.plans.load_verified(
                    "unbundled.json", sha, "https://example.invalid/", offline
                )

            with self.assertRaises(ValueError):
                load(True)
            expected = Path(root) / "which-gguf" / (sha + ".json")
            with (
                patch.object(ctx.plans, "urlopen", return_value=io.BytesIO(b"bad")),
                self.assertRaises(ValueError),
            ):
                load(False)
            self.assertFalse(expected.exists())
            with patch.object(ctx.plans, "urlopen", return_value=io.BytesIO(raw)):
                self.assertEqual(load(False), json.loads(raw))
            self.assertEqual(expected.read_bytes(), raw)
            self.assertEqual(load(True), json.loads(raw))
            expected.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                load(True)

    def test_build_specific_chat_buffers(self):
        for owner, quant, expected in [
            ("ggml-org", "Q8_0", 15808576),
            ("ggml-org", "BF16", 15808576),
            ("unsloth", "Q8_0", 10491968),
        ]:
            model = f"{owner}/Qwen3.5-0.8B-GGUF:{quant}"
            for mode in ("chat", "library", "batch"):
                code, raw, err = self.invoke(
                    model,
                    "--memory",
                    "12",
                    "--kv",
                    "f16",
                    "--context",
                    "2K",
                    "--json",
                    "--mode",
                    mode,
                )
                self.assertEqual(code, 0, err)
                result = json.loads(raw)
                self.assertEqual(result["build_specific"], owner == "ggml-org")
                (row,) = result["results"]
                self.assertEqual(
                    row["compute_bytes"], expected if mode == "chat" else 130292256
                )
                self.assertEqual(row["context_bytes"], 45367296)

    def test_gemma_3n_uses_distinct_chat_compute_for_the_larger_model(self):
        for size, chat in [("E2B", 29826592), ("E4B", 47259168)]:
            model = f"unsloth/gemma-3n-{size}-it-GGUF:Q4_K_M"
            for mode in ("library", "chat"):
                code, raw, err = self.invoke(
                    model,
                    "-m",
                    "16",
                    "--kv",
                    "f16",
                    "-c",
                    "2K",
                    "--mode",
                    mode,
                    "--json",
                )
                self.assertEqual(code, 0, err)
                result = json.loads(raw)
                self.assertEqual(result["build_specific"], size == "E4B")
                (row,) = result["results"]
                self.assertEqual(row["context_bytes"], 41943040)
                self.assertEqual(
                    row["compute_bytes"], chat if mode == "chat" else 140189696
                )
