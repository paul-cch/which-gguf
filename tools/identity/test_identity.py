"""Small integrity tests for the offline index, file matching and opt-in links."""

import hashlib
import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from cross import compare as compare_across
from gguf_id import (
    MXFP8_SHARD,
    Catalog,
    digest,
    load_index,
    origin,
    prepare,
    target_files,
)
from reuse import compare


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


class IntegrityTests(unittest.TestCase):
    def setUp(self):
        stack = tempfile.TemporaryDirectory()
        self.addCleanup(stack.cleanup)
        self.root = Path(stack.name)
        self.ref = ["sample/Public-GGUF", "a" * 40]
        other = [self.ref[0], "b" * 40]
        first, second = [f"Q4/M-Q4-{i:05d}-of-00002.gguf" for i in [1, 2]]
        self.first, self.second = first, second
        self.url = origin(self.ref, first)["url"]
        self.a = self.root / "renamed"
        self.b = self.root / "other name"
        self.a.write_bytes(b"GGUF" + b"A" * (4 << 20))
        self.b.write_bytes(b"GGUF" + b"B" * 40)
        self.one = sha(self.a.read_bytes())
        self.two = sha(self.b.read_bytes())
        self.manifest = sha(b"manifest")
        self.data = {
            "version": 1,
            "utc": "2026-12-23",
            "refs": [self.ref, other],
            "digests": {
                self.one: [self.a.stat().st_size, [[0, first], [1, first]]],
                self.two: [self.b.stat().st_size, [[0, second]]],
            },
            "ollama": [
                [tag, self.manifest, [["model", self.two, self.b.stat().st_size]]]
                for tag in ["example:1b", "example:latest"]
            ],
        }
        self.index = Catalog(self.data)

    def test_incompatible_engram_shard(self):
        index = Catalog(load_index())
        shard = index.file(MXFP8_SHARD)
        path = next(
            p for p in shard["hugging_face"] if p["path"].startswith("UD-Q8_K_XL/")
        )
        first = path["url"].replace("-00008-of-", "-00001-of-")
        self.assertIn("--ple", shard["warning"])
        self.assertEqual(prepare(index, first, [])["warning"], shard["warning"])
        self.assertNotIn(
            "warning", prepare(index, first.replace("UD-Q8_K_XL", "Q8_0"), [])
        )

    def test_digest_and_same_size_change(self):
        self.assertEqual(digest(self.a), (self.one, (4 << 20) + 4, True))
        original = self.b.stat().st_size
        with self.b.open("r+b") as f:
            f.seek(-1, os.SEEK_END)
            f.write(b"X")
        self.assertEqual(self.b.stat().st_size, original)
        result = self.index.scan([self.b], self.two)
        self.assertFalse(result["files"][0]["expected_matches"])
        self.assertFalse(result["files"][0]["indexed"])

    def test_parts_dont_cross_revisions(self):
        result = self.index.scan([self.a, self.b, self.b], None)
        self.assertEqual(
            [row["duplicate"] for row in result["files"]], [False, False, True]
        )
        self.assertEqual([g["matched"] for g in result["split_sets"]], [[1, 2], [1]])
        self.assertEqual([g["complete"] for g in result["split_sets"]], [True, False])
        self.assertEqual(result["split_sets"][1]["unlisted"], 1)
        with self.assertRaises(ValueError):
            target_files(self.index, self.url.replace("a" * 40, "b" * 40))

    def test_tag_prefix_and_blob_are_different(self):
        prefix = self.index.lookup(self.manifest[:12])
        self.assertEqual(prefix["kind"], "prefix")
        self.assertFalse(prefix["files"])
        self.assertEqual(
            prefix["manifests"], self.index.lookup("example:1b")["manifests"]
        )
        self.assertEqual(
            prefix["manifests"][0]["tags"], ["example:1b", "example:latest"]
        )
        layer = self.index.lookup("sha256-" + self.two.upper())
        self.assertFalse(layer["manifests"])
        self.assertEqual(len(layer["files"][0]["ollama"]), 2)
        with self.assertRaises(ValueError):
            self.index.lookup("sha256:abc")
        self.data["ollama"][1][2][0][2] += 1
        with self.assertRaises(ValueError):
            Catalog(self.data)

    def test_command_dry_run_and_no_overwrite(self):
        parent = self.root / "owned"
        parent.mkdir()
        (parent / "original").write_text("unchanged")
        result = prepare(self.index, self.url, [self.a])
        self.assertEqual(result["missing_bytes"], self.b.stat().st_size)
        self.assertFalse(result["linked"])
        with self.assertRaises(ValueError):
            prepare(self.index, self.url, [self.a], parent)
        self.assertEqual((parent / "original").read_text(), "unchanged")
        changed = self.root / "badfile"
        changed.write_bytes(b"Z" * self.b.stat().st_size)
        dest = self.root / "not-created"
        self.assertFalse(prepare(self.index, self.url, [changed], dest)["linked"])
        self.assertFalse(dest.exists())

    @unittest.skipUnless(os.name == "posix", "Symbolic links need POSIX")
    def test_renamed_input_links_only_exact_match(self):
        source = self.root / "old"
        source.symlink_to(self.a)
        dest = self.root / "output folder"
        result = prepare(self.index, self.url, [source], dest)
        self.assertEqual((dest / self.first).resolve(strict=True), self.a)
        self.assertFalse((dest / self.second).exists())
        self.assertEqual(
            shlex.split(result["command"]),
            [
                "hf",
                "download",
                self.ref[0],
                self.second,
                "--revision",
                self.ref[1],
                "--local-dir",
                str(dest),
            ],
        )
        self.assertEqual(sha(self.a.read_bytes()), self.one)
        complete = prepare(self.index, self.url, [self.b, self.a], self.root / "all")
        self.assertNotIn("command", complete)
        self.assertEqual(complete["missing_bytes"], 0)

    def test_rejects_noncanonical_targets(self):
        for url in [
            self.url.replace("Q4/", "../"),
            self.url.replace("Q4/", "%2e%2e/"),
            self.url.replace("Q4/", "Q4%5C/"),
            self.url.replace("Q4/", "-n/"),
            self.url.replace("Q4/", "Q*/"),
            self.url + "?file=bad",
            self.url.replace("00001-", "00002-"),
            self.url.replace(".co/", ".co.invalid/"),
            self.url.replace("a" * 40, "main"),
        ]:
            with self.subTest(url=url), self.assertRaises(ValueError):
                target_files(self.index, url)

    def test_summary_excludes_incomplete_sets(self):
        rows = []
        for prefix, series in [
            ("A", [self.a, self.b]),
            ("B", [self.b, self.b]),
            ("C", [self.a]),
        ]:
            for i, path in enumerate(series, 1):
                rows.append(
                    {
                        "repo_id": self.ref[0],
                        "revision": self.ref[1],
                        "path": f"{prefix}-{i:05d}-of-00002.gguf",
                        "part_index": i,
                        "part_count": 2,
                        "sha256": sha(path.read_bytes()),
                        "file_bytes": path.stat().st_size,
                        "all_parts_listed": len(series) == 2,
                    }
                )
        with self.assertRaises(ValueError):
            compare(rows)
        rows[3]["sha256"] = sha(b"Z" * rows[3]["file_bytes"])
        summary, pairs = compare(rows)
        self.assertEqual(summary["incomplete_sets"], 1)
        self.assertEqual(summary["pairs"], 1)
        self.assertEqual(pairs[0]["shared_bytes"], self.b.stat().st_size)
        self.assertEqual(pairs[0]["need_a_from_b"], self.a.stat().st_size)

    def test_partial_and_complete_downloads_across_repositories(self):
        self.data["refs"].append(["mirror/Model", "c" * 40])
        first = self.first.replace("Q4/", "other/")
        second = self.second.replace("Q4/", "other/")
        self.data["digests"][self.one][1].extend([[2, second], [2, self.first]])
        self.data["digests"][self.two][1].append([2, first])
        self.data["digests"][sha(b"A" * 41)] = [41, [[2, self.second]]]
        index = Catalog(self.data)
        offers = index.alternatives(self.url)["targets"]
        self.assertEqual([x["missing_bytes"] for x in offers], [0, 41])
        self.assertEqual([x["matched"] for x in offers], [[1, 2], [1]])
        self.assertEqual(offers[0]["repo_id"], "mirror/Model")
        # A renamed part can move to a different position in another repository.
        check = prepare(index, offers[0]["first_url"], [self.a, self.b])
        self.assertEqual(check["missing_bytes"], 0)
        self.assertEqual(check["matched"][1]["source"], str(self.a))
        incomplete = next(g for g in index.split_sets({self.one}) if g["unlisted"])
        self.assertIsNone(incomplete["missing_bytes"])
        self.assertIsNone(incomplete["first_url"])
        with self.assertRaises(ValueError):
            index.alternatives(self.url.replace("a" * 40, "b" * 40))

    def test_cross_table_rejects_conflicts_and_skips_partial_sets(self):
        rows = []
        for repo, digests in [("a", "AB"), ("b", "CA"), ("c", "A")]:
            for i, key in enumerate(digests, 1):
                rows.append(
                    {
                        "repo_id": repo + "/test",
                        "revision": repo * 40,
                        "path": f"file-{i:05d}-of-00002.gguf",
                        "file_bytes": ord(key),
                        "sha256": sha(key.encode()),
                        "part_index": i,
                        "part_count": 2,
                        "all_parts_listed": len(digests) == 2,
                    }
                )
        stats, pairs = compare_across(rows)
        self.assertEqual(stats["cross_repo_pairs"], 1)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["shared_sha256"], [sha(b"A")])
        self.assertEqual(pairs[0]["need_b_from_a"], ord("C"))
        with self.assertRaises(ValueError):
            compare_across(rows + [rows[0]])
        with self.assertRaises(ValueError):
            compare_across(rows[:-1] + [{**rows[-1], "file_bytes": 1}])
        with self.assertRaises(ValueError):
            compare_across(rows[:-1] + [{**rows[-1], "all_parts_listed": True}])


class PublishedChecks(unittest.TestCase):
    def test_published_example(self):
        tool = Path(__file__).with_name("gguf_id.py")
        result = json.loads(
            subprocess.check_output(
                [sys.executable, tool, "--json", "--lookup", "ac6da0dfba84"]
            )
        )
        (file,) = result["manifests"][0]["layers"]
        self.assertEqual(file["role"], "model")
        self.assertEqual(file["file_bytes"], 639150592)
        self.assertEqual(
            file["hugging_face"][0]["repo_id"], "Qwen/Qwen3-Embedding-0.6B-GGUF"
        )


if __name__ == "__main__":
    unittest.main()
