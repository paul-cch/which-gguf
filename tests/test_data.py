import csv
import json
import unittest
from pathlib import Path

import pyarrow.parquet as pq

from tools.collect import variants
from which_gguf import load_index

ROOT = Path(__file__).resolve().parents[1]


class DataTest(unittest.TestCase):
    def test_device_checks_cover_all_builds(self):
        index = load_index(offline=True)
        expected = {
            (s["repo"], s["revision"], b["quant"]): b
            for s in index["sources"] for b in s["variants"]
        }
        mib = 2**20
        for kind in ("fit-print", "template-checks"):
            remaining = expected.copy()
            with (ROOT / f"data/{kind}.csv").open(newline="") as stream:
                for r in csv.DictReader(stream):
                    build = remaining.pop((r["repo_id"], r["revision"], r["quant"]))
                    profile = index["profiles"][build["profile"]]
                    if kind == "fit-print":
                        state, compute = profile["f16"]["2048"]
                        total, repacked = build["model_bytes"], build["repacked_bytes"]
                        self.assertEqual(int(r["host_model_mib"]), (total - repacked) // mib)
                        self.assertEqual(int(r["host_context_mib"]), state // mib)
                        self.assertEqual(int(r["host_compute_mib"]), compute // mib)
                        self.assertEqual(int(r["repacked_bytes"]), repacked)
                        self.assertEqual(int(r["model_bytes"]), total)
                        self.assertEqual(int(r["context_bytes"]), state)
                        self.assertEqual(int(r["compute_bytes"]), compute)
                    else:
                        self.assertEqual(int(r["matching_plans"]), sum(map(len, profile.values())))
                        self.assertEqual(int(r["file_bytes"]), sum(f["bytes"] for f in build["files"]))
                        self.assertEqual(len(r["template_sha256s"].split("|")), len(build["files"]))
                        self.assertEqual(int(r["parts"]), len(build["files"]))
                        self.assertEqual(r["architecture"], build["architecture"])
            self.assertFalse(remaining)

    def test_browser_plans_cover_index_and_weight_overrides(self):
        index = load_index(offline=True)
        expected = {
            (s["repo"], v["quant"]): (s["revision"], v)
            for s in index["sources"] for v in s["variants"]
        }
        registry = (ROOT / "docs/repack.js").read_text().split("const Repacking = ")[1]
        recorded = {
            (sizes, wasm, linux)
            for sizes, variants in json.loads(registry.rstrip(";\n")).items()
            for wasm, linux, _ in variants
        }
        differences = set()
        with (ROOT / "data/browser-checks.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                revision, build = expected.pop((row["repo"], row["quant"]))
                self.assertEqual((row["status"], row["revision"]), ("ok", revision))
                plans = sum(map(len, index["profiles"][build["profile"]].values()))
                self.assertEqual(int(row["plans"]), plans)
                linux = int(row["linux_model_bytes"])
                wasm = int(row["wasm_model_bytes"])
                self.assertEqual(linux, build["model_bytes"])
                self.assertEqual(linux - wasm, int(row["linux_minus_wasm_bytes"]))
                if linux != wasm:
                    sizes = "-".join(str(f["bytes"]) for f in build["files"])
                    differences.add((sizes, wasm, linux))
        self.assertFalse(expected)
        self.assertEqual(differences, recorded)

    def test_table_matches_browser_index(self):
        index = load_index(offline=True)
        profiles = index["profiles"]
        expected = {}
        for source in index["sources"]:
            for b in source["variants"]:
                size = sum(f["bytes"] for f in b["files"])
                for kv, plans in profiles[b["profile"]].items():
                    for ctx, (state, compute) in plans.items():
                        expected[source["repo"], b["quant"], kv, int(ctx)] = (
                            b["model_bytes"],
                            state,
                            compute,
                            size,
                            source["revision"],
                            b["files"],
                        )
        cols = "repo_id quant kv_type context_tokens model_bytes context_bytes compute_bytes total_bytes file_bytes revision files".split()
        for batch in pq.ParquetFile(ROOT / "data/gguf.parquet").iter_batches(
            batch_size=2048, columns=cols
        ):
            for r in batch.to_pylist():
                key = tuple(r[k] for k in cols[:4])
                plan = (r["model_bytes"], r["context_bytes"], r["compute_bytes"])
                self.assertEqual(sum(plan), r["total_bytes"])
                self.assertEqual(
                    expected.pop(key), (*plan, r["file_bytes"], r["revision"], r["files"])
                )
        self.assertFalse(expected)

    def test_live_examples(self):
        index = load_index(offline=True)
        for case in json.loads((ROOT / "data/runtime-checks.json").read_text()):
            source = next(s for s in index["sources"] if s["repo"] == case["repo"])
            self.assertEqual(source["revision"], case["revision"])
            b = next(b for b in source["variants"] if b["files"][0]["sha256"] == case["sha256"])
            pair = index["profiles"][b["profile"]][case["cache"]][str(case["context"])]
            self.assertEqual([b["model_bytes"], *pair], case["loaded_bytes"])
            self.assertGreater(case["cli_peak_rss_kib"], 0)

    def test_incomplete_or_auxiliary_files_stay_out(self):
        def file(path):
            return {"rfilename": path, "size": 12345, "lfs": {"sha256": "a" * 64}}

        first = file("model-Q4_K_M-00001-of-00002.gguf")
        second = file("model-Q4_K_M-00002-of-00002.gguf")
        other = [
            file(f)
            for f in [
                "mmproj-Q4_K_M.gguf",
                "MTP/mtp-model-Q5_0.gguf",
                "../outside-Q4_0.gguf",
                "model-Q4_0;exit.gguf",
            ]
        ]
        self.assertEqual(list(variants([first, *other])), [])
        (result,) = variants([second, first, *other])
        self.assertEqual(result["files"][0]["path"], first["rfilename"])
        single = file("model-Q4_K_M.gguf")
        (result,) = variants([second, first, single])
        self.assertEqual(len(result["files"]), 1)


if __name__ == "__main__":
    unittest.main()
