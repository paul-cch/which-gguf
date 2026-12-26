"""Sanity checks for the exact build set, fixed hardware samples and placement controls."""

from __future__ import annotations

import csv
import gzip
import io
import json
import tarfile
import unittest
from pathlib import Path

import which_gguf_device as planner

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BUILD = "7b923e60af99239b876f33c192b736623ab573cf"
QWEN = "unsloth/Qwen4-35B-A3B-GGUF"


def rows(name):
    with (DATA / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


class Experts(unittest.TestCase):
    def test_sizing_headers_select_exactly_the_routed_builds(self):
        marked = {(r["repo"], r["quant"]) for r in rows("moe-builds.csv")}
        with tarfile.open(fileobj=io.BytesIO(planner.bundle(True)), mode="r:xz") as pack:
            index = json.load(pack.extractfile(pack.next()))
            ends = {
                entry.name.removeprefix("templates/"): planner.expert_end({"template": pack.extractfile(entry).read()})
                for entry in pack if entry.name.startswith("templates/")
            }
        from tools.device_site import expert_limits
        routed = {}
        for build in index["builds"]:
            last = max(ends[p["template"]] for p in build["parts"])
            if last:
                routed[build["repo"], build["quant"]] = min(last, build["layers"])
        self.assertEqual(len(marked), 614)
        self.assertEqual(set(routed), marked)
        self.assertEqual(routed, expert_limits())

    def test_expert_limits_use_physical_block_numbers(self):
        from tools.device_site import expert_limits

        limits = expert_limits()
        self.assertEqual(len(limits), 614)
        self.assertEqual(limits["unsloth/Inkling-2-Mini-GGUF", "UD-IQ4_XS"], 24)
        self.assertEqual(limits["ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF", "MXFP4"], 38)
        self.assertEqual(limits[QWEN, "UD-IQ2_XXS"], 40)

    def test_software_vulkan_cpu_endpoints(self):
        ref = json.loads(gzip.decompress((ROOT / "docs/moe/plans.json.gz").read_bytes()))
        available = {}
        for src in ref["sources"]:
            for b in src["builds"]:
                group = ref["groups"][b["group"]]
                plan, = [r for r in group["kv"]["f16"]["rows"] if r[:2] == [32768, 0]]
                available[src["repo"], b["quant"], src["revision"]] = (group["layers"], plan)
        found = {}
        for r in rows("moe-expert-samples.csv"):
            key = r["repo_id"], r["quant"], r["revision"]
            layers, plan = available[key]
            self.assertEqual((r["kv"], r["context_tokens"], int(r["main_layers"])), ("f16", "32768", layers))
            count = int(r["n_cpu_moe"])
            seen = found.setdefault(key, {})
            self.assertNotIn(count, seen)
            seen[count] = [int(x) for k, x in r.items() if k.endswith("_mib")]
            if count == layers:
                for idx, field in ((2, 0), (5, 4)):
                    parts = plan[idx:idx + 3]
                    self.assertEqual(seen[count][field:field + 4], [n >> 20 for n in parts + [sum(parts)]])
        self.assertEqual(set(found), set(available))
        for key, counts in found.items():
            n = available[key][0]
            self.assertEqual(set(counts), {0, n // 2, n})
        self.assertEqual(sum(len({tuple(z) for z in r.values()}) == 1 for r in found.values()), 380)

    def test_same_commit_same_files_and_gpu_weight_deltas(self):
        pairs = {}
        for r in rows("qwen4-expert-backends.csv"):
            key = r["repo_id"], r["quant"], r["revision"]
            self.assertEqual((r["llama_commit"], r["kv"], r["context_tokens"]), (BUILD, "q8_0", "32768"))
            d = pairs.setdefault(key, {}).setdefault(r["device"], {})
            n = int(r["n_cpu_moe"])
            self.assertNotIn(n, d)
            d[n] = [int(r[k + "_mib"]) for k in ("device_model", "host_model", "device_total", "host_total")]
        self.assertEqual(len(pairs), 55)
        effects = []
        for (repo, quant, _), groups in pairs.items():
            self.assertEqual(set(groups), {"MTL0", "Vulkan0"})
            for device, records in groups.items():
                self.assertEqual(set(records), {0, 14, 16, 18, 40})
                for values in records.values():
                    self.assertEqual(sum(values[:2]), sum(records[0][:2]))
                if (repo, quant) == (QWEN, "UD-IQ4_XS"):
                    self.assertEqual(records[14][0] - records[16][0], 832 if device == "MTL0" else 0)
                    self.assertEqual(sum(records[14][2:]), sum(records[16][2:]))
            effects.append(tuple(groups[d][0][0] - groups[d][40][0] for d in ("MTL0", "Vulkan0")))
        self.assertTrue(all(0 <= v <= m and m > 0 for m, v in effects))
        self.assertEqual(sum(m == v for m, v in effects), 10)
        self.assertEqual(sum(v == 0 for _, v in effects), 33)


if __name__ == "__main__":
    unittest.main()
