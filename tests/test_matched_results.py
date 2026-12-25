"""Use checked code identities and synthetic scores for the two paired exports."""

import json
import math
import unittest
from pathlib import Path

from tools.cache_study import matched_results as report

m = report.m


def fixture():
    """Generate mock predictions. The order of readings and summaries differs."""
    layouts = json.loads(report.LAYOUT.read_bytes())
    sizes = report.layouts(layouts)
    q8, q4 = report.TYPES
    observations = {}
    for name in m.MODELS:
        for n in m.SIZES:
            for i, (k, v) in enumerate((*m.PAIRS, (q8, q8), (q4, q4))):
                scale = 0.07 if n == m.SIZES[0] else 0.045
                observations[name, n, k, v] = [
                    (
                        idx,
                        idx if (idx + i) % 9 < 6 else 3,
                        math.log(2.5 + scale * i + (idx // 1023) / 10),
                    )
                    for idx in range(m.COUNT)
                ]

    def measurements(cases):
        for name, n, k, v in cases:
            data = observations[name, n, k, v]
            mem = sizes[name, n][k, v]
            logs = {
                field: [round(mem[key] / 2**20, 2)] if mem[key] else []
                for field, key in (
                    ("KV", "kv_bytes"),
                    ("rotation", "rotation_bytes"),
                    ("RS", "recurrent_bytes"),
                )
            }
            yield {
                "model": name,
                "context_tokens": n,
                "key_type": k,
                "value_type": v,
                "predictions": m.COUNT,
                "seconds": 10,
                "peak_kib": 100,
                "exit": 0,
                "status": "ok",
                "stop": None,
                "log_sha256": "b" * 64,
                "records_sha256": "c" * 64,
                "buffers_mib": logs,
                "ppl": m.ppl(data),
                "vocab": 10000,
            }

    base = dict(
        **m.setup(),
        binary_sha256="a" * 64,
        results=list(measurements(m.TESTS)),
        omitted=[],
        **m.summarize(observations),
    )
    more = {}
    for model in m.MODELS:
        extra = [[model, n, f, f] for n in m.SIZES for f in report.TYPES]
        traces = {
            (n, f): observations[model, n, f, f]
            for n in m.SIZES
            for f in ("f16", q8, q4)
        }
        more[model] = dict(
            schema=1,
            runner_sha256=m.digest(Path(report.uniform.__file__)),
            reference_sha256=report.digest(base),
            reference_runner_sha256=base["runner_sha256"],
            binary_sha256=base["binary_sha256"],
            tests=extra,
            results=list(measurements(extra)),
            omitted=[],
            **report.uniform.compare(model, traces),
        )
    return base, more, layouts


class PairedResultsTests(unittest.TestCase):
    def test_nonoverlapping_rows_and_runtime_layout(self):
        base, more, layout = fixture()
        rows, totals, site = report.export(base, more, layout)
        self.assertEqual(len(site["settings"]), len(totals))
        self.assertEqual(len(rows), 80)
        self.assertEqual({row["predictions"] for row in rows}, {1023})
        self.assertEqual(sum(row["predictions"] for row in totals), 81840)
        self.assertEqual(
            len({tuple(row[k] for k in (*report.KEY, "passage")) for row in rows}), 80
        )
        self.assertEqual(
            len([s for s in site["settings"] if s["model"] == "qwen4"]), 10
        )
        self.assertEqual(rows[-17]["context_bytes"], int(180.75 * 2**20))
        self.assertEqual(len(site["comparisons"]), 20)
        self.assertEqual(
            len([s for s in site["settings"] if s["model"] == "glimmer"]), 10
        )
        self.assertEqual(site["extra"]["glimmer"], report.digest(more["glimmer"]))
        self.assertEqual(site["reference"], report.digest(base))
        self.assertNotIn("records_sha256", json.dumps(site))

    def test_library_and_cli_use_different_glimmer_sliding_windows(self):
        layout = json.loads(report.LAYOUT.read_bytes())
        sizes = report.layouts(layout)
        for n in (2048, 16384):
            for row in sizes["qwen4", n].values():
                self.assertEqual(row["compact_context_bytes"], row["context_bytes"])
        f16 = sizes["glimmer", 16384]["f16", "f16"]
        self.assertEqual(f16["compact_context_bytes"], int(295.75 * 2**20))
        self.assertEqual(f16["context_bytes"], 832 * 2**20)
        glimmer = layout["models"]["glimmer"]
        glimmer["context_bytes"] = glimmer["compact_context_bytes"]
        with self.assertRaisesRegex(ValueError, "Glimmer sliding-window"):
            report.layouts(layout)

    def test_cross_checks_changes_ratios_and_earlier_digest(self):
        base, more, layout = fixture()
        more["glimmer"]["comparisons"][-1]["ratio"] += 0.1
        with self.assertRaisesRegex(ValueError, "matched ratios"):
            report.export(base, more, layout)
        more["glimmer"]["settings"][0]["gained"] += 1
        with self.assertRaisesRegex(ValueError, "changes from F16"):
            report.export(base, more, layout)
        more["glimmer"]["results"][0]["buffers_mib"]["KV"][0] += 0.01
        with self.assertRaisesRegex(ValueError, "runtime allocation"):
            report.export(base, more, layout)
        more["glimmer"]["reference_sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "reference"):
            report.export(base, more, layout)
        base["settings"][1]["passages"][0]["trace"] = [42]
        with self.assertRaisesRegex(ValueError, "passage fields"):
            report.export(base, more, layout)

    def test_reject_partial_or_repeated_model(self):
        base, more, layout = fixture()
        with self.assertRaisesRegex(ValueError, "one uniform run"):
            report.export(base, {"qwen4": more["qwen4"]}, layout)
        more["glimmer"] = more["qwen4"]
        with self.assertRaisesRegex(ValueError, "protocol"):
            report.export(base, more, layout)

    def test_missing_setting_and_unmatched_header(self):
        base, more, layout = fixture()
        base["settings"][3] = base["settings"][4]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            report.export(base, more, layout)
        layout["models"]["glimmer"]["header_sha256"][0] = "e" * 64
        with self.assertRaisesRegex(ValueError, "header"):
            report.export(base, more, layout)
