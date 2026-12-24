"""Public links must select the indexed build without contacting the linked model."""

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

import which_gguf as plans


class HubLinks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = plans.load_index(offline=True)
        cls.source = next(
            s for s in cls.index["sources"] if s["repo"] == "unsloth/Qwen4-35B-A3B-GGUF"
        )
        cls.build = next(b for b in cls.source["variants"] if b["quant"] == "UD-Q4_K_M")
        cls.url = f"https://huggingface.co/{cls.source['repo']}/blob/main/{cls.build['files'][-1]['path']}"

    def test_all_shards_and_revisions(self):
        for src in self.index["sources"]:
            for b in src["variants"]:
                for f in b["files"]:
                    address = plans.hub_link(
                        f"https://hf.co/{src['repo']}/resolve/{src['revision']}/{f['path']}?download=true#ignored"
                    )
                    self.assertEqual(
                        plans.catalog_link(self.index, address),
                        (src["repo"], b["quant"]),
                    )

    def test_hf_model_uris(self):
        repo = self.source["repo"]
        rev = self.source["revision"]
        path = self.build["files"][-1]["path"]
        for prefix in ("hf://", "hf://models/"):
            query = plans.hub_link(f"{prefix}{repo}@{rev}/{path}")
            self.assertEqual(
                plans.catalog_link(self.index, query), (repo, self.build["quant"])
            )
            self.assertEqual(
                plans.hub_link(f"{prefix}{repo}/a.GGUF"), (repo, "main", "a.GGUF", None)
            )
            for bad in (
                f"{repo}@dev",
                f"{repo}/../x.gguf",
                f"{repo}/x.gguf?private",
                "buckets/example",
                "spaces/example",
                "datasets/example",
            ):
                with self.assertRaises(ValueError):
                    plans.hub_link(prefix + bad)
        with self.assertRaises(ValueError):
            plans.hub_link("https://hf.co/buckets/example/resolve/main/f.gguf")

    def test_later_shard_is_not_a_smaller_file_or_different_quant(self):
        with (
            patch.object(plans, "urlopen", side_effect=AssertionError),
            redirect_stdout(io.StringIO()) as out,
        ):
            plans.main(
                [
                    self.url + "?token=omit#private",
                    "--memory",
                    "12",
                    "--json",
                    "--offline",
                ]
            )
        (row,) = json.loads(out.getvalue())
        self.assertEqual(row["quant"], self.build["quant"])
        self.assertEqual(row["files"], self.build["files"])
        self.assertEqual(row["status"], "over")
        self.assertIsNone(row["command"])
        self.assertNotIn("omit", out.getvalue())
        self.assertNotIn("private", out.getvalue())

    def test_base_link_resolves_only_the_exact_upstream_model(self):
        with redirect_stdout(io.StringIO()) as out:
            plans.main(
                [
                    "https://huggingface.co/Qwen/Qwen4-35B-A3B",
                    "-m",
                    "64",
                    "--all",
                    "--offline",
                    "--json",
                ]
            )
        repos = {
            s["repo"]
            for s in self.index["sources"]
            if s["base_model"] == "Qwen/Qwen4-35B-A3B"
        }
        rows = json.loads(out.getvalue())
        self.assertTrue(rows)
        self.assertTrue(all(r["repo"] in repos for r in rows))
        self.assertTrue(all(r["revision"] in r["command"] for r in rows))

    def test_fail_closed_and_omit_private_parameters(self):
        errors = [
            [self.url.replace("blob/main", "blob/other")],
            [self.url.replace("huggingface.co", "not-huggingface.co")],
            [self.url.replace("https:", "http:")],
            [self.url.replace("https://", "https://demo:password@")],
            [self.url.replace("blob/main/", "blob/main/../")],
            [self.url.replace(".gguf", ".gguf.bak")],
            [self.url.replace(".gguf", "-new.gguf")],
            [self.url, "--quant", "Q8_0"],
            ["https://huggingface.co/spaces/demo/model"],
            ["https://huggingface.co/datasets/demo/model"],
        ]
        for argv in errors:
            argv[0] += "?token=omit"
            with (
                self.subTest(case=argv[0]),
                redirect_stdout(io.StringIO()) as out,
                redirect_stderr(io.StringIO()) as err,
                self.assertRaises(SystemExit) as exc,
            ):
                plans.main([*argv, "-m", "16", "--offline", "--json"])
            self.assertEqual(exc.exception.code, 2)
            self.assertNotIn("omit", err.getvalue())
            self.assertNotIn("password", err.getvalue())
            self.assertFalse(out.getvalue())
