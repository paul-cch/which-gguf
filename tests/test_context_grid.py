"""Check lossless aligned planner exports, including changes in compute allocation."""

import copy
import json
import unittest

from tools.cache_study import context_export as export

grid = export.grid


class AlignedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = json.loads(export.CATALOG.read_bytes())
        cls.mixed = json.loads(export.INDEX.read_bytes())
        cls.tables, cls.groups = grid.profiles(cls.catalog, cls.mixed)

    def test_sizes_and_probe_selection(self):
        counts = [0, 0, 0]
        for group, table in zip(self.groups, self.tables, strict=True):
            sizes = grid.contexts(group[0][1])
            counts[0] += len(sizes) * len(table)
            counts[2] += len(sizes) * len(table) * len(group)
            for tag, b in group[1:]:
                probes = grid.held_out(tag, b, table["f16"])
                self.assertEqual(sorted(set(probes)), probes)
                self.assertEqual(probes, grid.held_out(tag, b, table["f16"]))
                self.assertTrue(all(n in sizes for n in probes))
                self.assertLessEqual(sizes[-1], min(b["context_limit"], 262144))
                if len(sizes) > 1:
                    self.assertTrue(all(str(n) not in table["f16"] for n in probes))
                    self.assertIn(2304, probes)
                else:
                    self.assertEqual(probes, [2048])
                counts[1] += len(probes) * len(table)
        self.assertEqual(counts, [467277, 73824, 13044885])

    def test_lossless(self):
        for series in (
            [4],
            [4, 4, 4],
            [5, 7, 9, 2, 2, 8],
            [2**36, 2**36 - 32, 2**36 - 64, 2**36],
        ):
            self.assertEqual(export.unpack(export.pack(series), len(series)), series)
        for codes in (
            [1, 1],
            [1, 1, 1, 2, 3],
            [2, -1, 3],
            [2, 1, -2],
            [1, 3.0, 7],
            [1, True, 1],
            [2, 2**36, 3],
        ):
            with self.assertRaises(ValueError):
                export.unpack(codes, 2)

    def test_repeated_columns_and_nonmonotone_bytes(self):
        group = [(("a", "b", "c"), {"context_limit": 2816})]
        table = {"f16": {"2048": [100, 40]}, "q4_0": {"2048": [35, 40]}}
        dense = {
            "f16": [[100, 40], [110, 42], [120, 44], [130, 28]],
            "q4_0": [[35, 40], [37, 42], [39, 44], [41, 28]],
        }
        series = []
        section = export.encode(dense, series, {})
        self.assertEqual(len(series), 3)
        data = dict(series=series, profiles=[section])
        self.assertEqual(export.expand(data, 0, group, table), dense)
        corrupt = copy.deepcopy(data)
        corrupt["profiles"][0]["q4_0"][0] = section["f16"][0]
        with self.assertRaises(ValueError):
            export.expand(corrupt, 0, group, table)

    def test_formatter_checks_all_bytes(self):
        _, ref = self.groups[12][0]
        header = " ".join(str(ref[k]) for k in grid.META)
        val = self.tables[12]["f16"]["2048"]
        anchor = {"f16": {"2048": val}}

        def line(n, ctx, compute):
            return (
                f"f16 {n} {ref['model_bytes']} {ctx} {compute} {ref['repacked_bytes']}"
            )

        expected = [header, line(2048, *val), line(2304, 122683392, 121674752)]

        def parse(lines):
            return grid.parse("\n".join(lines), ref, anchor, [2048, 2304])

        self.assertEqual(parse(expected)["f16"][2048], val)
        for damaged in (
            expected[:-1],
            expected + [expected[-1]],
            ["wrong"] + expected[1:],
            [header, line(2048, val[0] + 1, val[1]), expected[-1]],
            [header, expected[1], line(2560, 10, 20)],
        ):
            with self.assertRaises(ValueError):
                parse(damaged)
