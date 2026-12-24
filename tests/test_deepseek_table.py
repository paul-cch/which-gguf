"""Offline tests for the standalone and bundled IQ4_NL table checker."""

import csv
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.deepseek import table_check as check

ROOT = Path(__file__).resolve().parents[1]


class TableTests(unittest.TestCase):
    def test_exact_published_headers(self):
        expected = {
            "ISTA-DASLab": (
                320,
                "263871c90562123dfc3c1ae687ca9f0701646ac58af182b3368dd6debf9e4586",
            ),
            "Unsloth standalone": (
                192,
                "6d9f3f054fe9c4f61c2c2e343c9f874c3f055519fa611726d300e86659ea01d7",
            ),
            "Unsloth shard 5": (
                192,
                "5c1676ec2db05a13a463b5a590214187da532061718266ff87975f3c0e48ad93",
            ),
        }
        got = {
            k: (len(b), hashlib.sha256(b).hexdigest()) for k, b in check.HEADERS.items()
        }
        self.assertEqual(got, expected)
        self.assertEqual(check.PAYLOAD_BYTES, 768022850 * 144)

    def test_one_file_proves_three_hashes_on_a_small_fixture(self):
        body = b"example-data" * 354321
        sums = {
            k: hashlib.sha256(h + body).hexdigest() for k, h in check.HEADERS.items()
        }
        with (
            tempfile.TemporaryDirectory() as td,
            patch.multiple(check, PAYLOAD_BYTES=len(body), SHA256=sums),
        ):
            p = Path(td) / "copy with a space"
            for name, header in check.HEADERS.items():
                p.write_bytes(header + body)
                self.assertEqual(check.verify(p), name)
                self.assertEqual(p.read_bytes(), header + body)
            for bad in [
                header + body[:-1],
                header + body + b"x",
                header + body[:-1] + b"x",
                b"?" + header[1:] + body,
            ]:
                p.write_bytes(bad)
                with self.assertRaises(ValueError):
                    check.verify(p)
            p.write_bytes(header + body)
            sums["ISTA-DASLab"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "mismatch"):
                check.verify(p)
            with self.assertRaises(ValueError):
                check.verify(Path(td))

    def test_measurement_grid_agrees_with_the_reference(self):
        data = ROOT / "data"
        with (data / "deepseek-ple-reuse.csv").open() as f:
            options = list(csv.DictReader(f))
        with (data / "deepseek-ple-ista.csv").open() as f:
            normal = list(csv.DictReader(f))
        settings = {
            (q, str(2048 << i), k)
            for q in ["IQ1_S", "IQ1_M", "IQ2_XXS"]
            for i in range(8)
            for k in ["f16", "q8_0", "q4_0"]
        }
        self.assertEqual(len(options), 216)
        self.assertEqual(len(normal), 72)

        def key(row):
            return row["build"], row["context_tokens"], row["cache"]

        def sizes(row):
            return tuple(
                int(row[n]) for n in ("model_mib", "context_mib", "compute_mib")
            )

        baseline = {key(v): sizes(v) for v in normal}
        self.assertEqual(set(baseline), settings)
        self.assertEqual(
            {(key(v), v["existing_table"]) for v in options},
            {
                (k, name)
                for k in settings
                for name in ("UD-IQ1_S", "UD-IQ1_M", "standalone")
            },
        )
        for row in options:
            self.assertEqual(sizes(row), baseline[key(row)])
