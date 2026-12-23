import json
import unittest
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]


class VisionDataTest(unittest.TestCase):
    def test_projector_measurements_and_packaged_choices(self):
        index = json.loads((ROOT / "docs/vision.json").read_bytes())

        files = {(p["repo"], p["path"]): p for p in index["files"]}
        seen = set()
        for row in pq.ParquetFile(ROOT / "data/vision.parquet").read().to_pylist():
            source = row["repo_id"], row["filename"]
            cap = row["image_max_override"]
            self.assertNotIn((source, cap), seen)
            seen.add((source, cap))
            record = files[source]
            self.assertEqual(row["file_sha256"], record["sha256"])
            self.assertEqual(row["text_repo_ids"], record["text_repos"])
            self.assertEqual(row["embedding_width"], record["width"])
            self.assertEqual(
                row["total_bytes"], row["weight_bytes"] + row["work_output_bytes"]
            )
            self.assertEqual(json.loads(row["storage_bytes_json"]), record["types"])
            chosen = record["choices"].get(str(cap))
            self.assertEqual(row["in_picker"], chosen is not None)
            if chosen:
                self.assertEqual(
                    chosen[:2], [row["image_max_tokens"], row["total_bytes"]]
                )
        self.assertEqual(len(seen), index["counts"]["projector_plans"])
        self.assertTrue(all((source, 0) in seen for source in files))
        self.assertEqual(
            sum(len(p["choices"]) for p in files.values()), index["counts"]["in_picker"]
        )

    def test_paired_rows_use_the_extra_text_allocation(self):
        vision = json.loads((ROOT / "docs/vision.json").read_bytes())
        catalog = json.loads((ROOT / "docs/catalog.json").read_bytes())
        builds = {
            (s["repo"], b["quant"]): (s["revision"], b)
            for s in catalog["sources"]
            for b in s["variants"]
        }
        files = {(p["repo"], p["path"]): p for p in vision["files"]}
        count = 0
        for batch in pq.ParquetFile(ROOT / "data/vision_plans.parquet").iter_batches(
            batch_size=2048
        ):
            for r in batch.to_pylist():
                revision, build = builds[r["repo_id"], r["quant"]]
                self.assertEqual(revision, r["revision"])
                p = files[r["projector_repo_id"], r["projector_filename"]]
                self.assertIn(r["repo_id"], p["text_repos"])
                self.assertEqual(p["sha256"], r["projector_sha256"])
                cap, size, ub = p["choices"][str(r["image_max_override"])]
                self.assertEqual(
                    [r["image_max_tokens"], r["projector_bytes"], r["microbatch"]],
                    [cap, size, ub],
                )
                self.assertEqual(r["batch"], max(512, ub))
                kv, ctx = r["kv_type"], str(r["context_tokens"])
                profile = build["profile"]
                normal = catalog["profiles"][profile][kv][ctx]
                text = (
                    normal
                    if ub == 128
                    else vision["batches"][str(profile)][str(ub)][kv][ctx]
                )
                self.assertEqual([r["context_bytes"], r["compute_bytes"]], text)
                delta = sum(text) - sum(normal)
                self.assertEqual(delta, r["text_batch_delta_bytes"])
                self.assertEqual(size + delta, r["vision_delta_bytes"])
                self.assertEqual(
                    r["total_bytes"], build["model_bytes"] + sum(text) + size
                )
                disk = sum(f["bytes"] for f in build["files"]) + p["bytes"]
                self.assertEqual(r["download_bytes"], disk)
                count += 1
        self.assertEqual(count, vision["counts"]["combined_plans"])
