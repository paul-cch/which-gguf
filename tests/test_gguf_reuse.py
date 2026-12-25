"""Verify the offline table checker with real layouts and small substitute data."""

import copy
import hashlib
import io
import json
import shlex
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.table_reuse import export
from tools.table_reuse import gguf_reuse as gg

ROOT = Path(__file__).resolve().parents[1]
INDEX, HEADERS = gg.load()
RECEIPT = json.loads((ROOT / "data/gguf-table-measurements.json").read_bytes())


def fixture():
    # The first and third files have an identical header and length, but
    # completely different values. The second has a padded payload.
    rows = [
        (b"GGUF-1", b"1234", 0),
        (b"GGUF-other", b"1234", 2),
        (b"GGUF-1", b"1235", 0),
    ]
    raw = [h + b + bytes(n) for h, b, n in rows]
    keys = [hashlib.sha256(buf).hexdigest() for buf in raw]
    headers = {k: h for k, (h, _, _) in zip(keys, rows, strict=True)}
    records = {}
    for i, (k, buf) in enumerate(zip(keys, raw, strict=True)):
        records[k] = {
            "payload_bytes": 4,
            "padding_bytes": rows[i][-1],
            "size": len(buf),
            "group": keys[0 if i < 2 else i],
        }
    return keys, headers, records, raw


class TableChecks(unittest.TestCase):
    def test_published_headers_describe_one_complete_table(self):
        # GGML type id, weights per block and bytes per block in b13638.
        storage = {
            "Q4_0": (2, 32, 18),
            "Q5_1": (7, 32, 24),
            "Q8_0": (8, 32, 34),
            "Q4_K": (12, 256, 144),
            "Q5_K": (13, 256, 176),
            "Q6_K": (14, 256, 210),
            "IQ4_NL": (20, 32, 18),
            "BF16": (30, 1, 2),
        }
        name = b"per_layer_token_embd.weight"
        for key, header in HEADERS.items():
            record = INDEX["records"][key]
            self.assertEqual(struct.unpack_from("<4sIQ", header), (b"GGUF", 3, 1))
            offset = header.rindex(struct.pack("<Q", len(name)) + name) + 8 + len(name)
            code, block, width = storage[record["format"]]
            dims = struct.unpack_from("<IQQIQ", header, offset)
            self.assertEqual(dims, (2, *record["shape"], code, 0))
            self.assertEqual(dims[1] % block, 0)
            self.assertEqual(dims[1] // block * dims[2] * width, record["payload_bytes"])
            self.assertFalse(any(header[offset + struct.calcsize("<IQQIQ") :]))

    def test_hash_alternate_headers_both_ways(self):
        keys, headers, records, raw = fixture()
        with tempfile.TemporaryDirectory() as tmp, patch.object(gg, "BLOCK", 3):
            f = Path(tmp) / "renamed.table"
            for i, data in enumerate(raw):
                f.write_bytes(data)
                sha, proof = gg.identify(f, records, headers, True)
                self.assertEqual(sha, keys[i])
                self.assertEqual(proof, sorted(keys[:2]) if i < 2 else [keys[2]])
                self.assertEqual(f.read_bytes(), data)
                self.assertEqual(gg.identify(f, records, headers), (keys[i], []))

    def test_reject_incomplete_growing_and_wrong_files(self):
        _, headers, records, raw = fixture()
        for bad in (
            raw[0][:-1],
            raw[0] + b"x",
            raw[0][:-1] + b"0",
            b"XXXX" + raw[0][4:],
        ):
            with self.assertRaises(ValueError):
                gg.check_stream(io.BytesIO(bad), len(raw[0]), records, headers, True)
        with self.assertRaises(ValueError):
            gg.check_stream(
                io.BytesIO(raw[1][:-1] + b"z"), len(raw[1]), records, headers, True
            )

    def test_wrong_group_cannot_pass_the_offline_proof(self):
        keys, headers, records, raw = fixture()
        records[keys[2]]["group"] = keys[0]
        with self.assertRaisesRegex(ValueError, "alternate header"):
            gg.check_stream(io.BytesIO(raw[0]), len(raw[0]), records, headers, True)

    def test_every_switch_has_two_cli_results_and_no_extra_table(self):
        paths, switches = export.export(INDEX, RECEIPT)
        self.assertEqual((len(HEADERS), len(paths), len(switches)), (44, 87, 1054))
        self.assertEqual(len({r["target"] for r in switches}), 85)
        self.assertEqual(sum(not r["identical_file"] for r in switches), 651)
        self.assertEqual(sum(r["available_switches"] for r in paths), 1054)
        src = gg.select(INDEX["files"], "deepseek/unsloth/UD-IQ2_XXS")
        dest = gg.transfers(INDEX, src)[0]
        self.assertEqual(dest["target"], "deepseek/unsloth/UD-Q2_K_XL")
        self.assertEqual((len(dest["files"]), dest["saved_bytes"]), (6, 135172021792))
        # The table is part 7 here. Other publishers put it in the middle.
        self.assertTrue(dest["skip"].endswith("-00007-of-00007.gguf"))
        self.assertEqual(dest["download_bytes"], sum(f["bytes"] for f in dest["files"]))

    def test_missing_plan_or_edited_measurement_stops_export(self):
        for corrupt in ("missing", "changed", "extra"):
            test = copy.deepcopy(RECEIPT)
            rows = test["rows"]
            if corrupt == "missing":
                rows.pop()
            elif corrupt == "changed":
                rows[3][-1] += 1
            else:
                rows.append(rows[1])
            with self.assertRaises(ValueError):
                export.export(INDEX, test)

    def test_same_size_and_format_do_not_imply_a_match(self):
        a, b = [
            gg.select(INDEX["files"], name)
            for name in ("qwen4/unsloth/UD-IQ2_XXS", "qwen4/AtomicChat/AD-Q4-Quality")
        ]
        i, j = [INDEX["records"][x["sha256"]] for x in [a, b]]
        self.assertEqual((i["size"], i["format"]), (j["size"], j["format"]))
        self.assertNotEqual(i["group"], j["group"])
        targets = {r["target"] for r in gg.transfers(INDEX, a)}
        self.assertNotIn(b["id"], targets)
        self.assertIn("qwen4/QUASAR-QAT/QUASAR-IQ2_XXS", targets)

    def test_planner_excludes_self_and_failed_targets(self):
        for file in INDEX["files"]:
            matches = gg.transfers(INDEX, file)
            self.assertNotIn(file["id"], [r["target"] for r in matches])
            self.assertFalse(any("magnitudedev" in r["target"] for r in matches))

    def test_path_cannot_inject_commands_or_ple_separators(self):
        f = gg.select(INDEX["files"], "deepseek/unsloth/UD-IQ1_S")
        t = gg.transfers(INDEX, f)[0]
        path = "./A user's file $(printf bad).gguf"
        script = gg.command(path, f["sha256"], t, t["files"], False)
        self.assertEqual(shlex.split(script.splitlines()[2]), ["table=" + path])
        for bad in ("./a,b", "../foo", "./a\nb", "./x\x00", "-e"):
            with self.assertRaises(ValueError):
                gg.command(bad, f["sha256"], t, t["files"], False)
        for key in ("../file.gguf", "-r/file.gguf", "part;exit.gguf", "file $(x).gguf"):
            with self.assertRaises(ValueError):
                gg.command(path, f["sha256"], t, [{"path": key}], True)


if __name__ == "__main__":
    unittest.main()
