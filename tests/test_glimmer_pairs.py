"""Verify the six-way merge without loading any models or real answers."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from tools.glimmer import paired


def fixture(root):
    """Make two audited-shaped CSVs and private answer files, reusing BF16."""
    earlier, later = [], []
    old, new = root / "earlier", root / "later"
    old.mkdir()
    new.mkdir()
    for i in range(100):
        answers = dict.fromkeys(paired.VARIANTS, "42")
        # A change in the answer need not change its relaxed score.
        answers.update(int4="41", compact="41", wide="35", q4="35")
        if i % 2:
            answers.update(q8="41")
        for n, variant in enumerate((*paired.ORIGINAL, *paired.FOLLOWUP)):
            current = n >= len(paired.ORIGINAL)
            key = paired.FOLLOWUP[variant] if current else variant
            text = answers[key]
            row = {
                "row": i,
                "group": "human" if i % 2 else "machine",
                "image_sha256": f"{i:064x}",
                "variant": variant,
                "cap": 256,
                "empty": False,
                "exact": text == "42",
                "relaxed": text != "35",
                "prompt_tokens": 42,
                "completion_tokens": 1,
                "length_limit": False,
                "seconds": 0.25,
                "server_peak_kib": 1024,
            }
            if not current or key != "bf16":
                point = dict(row, answer=text, signature=["private-example"])
                folder = new if current else old
                (folder / f"{variant}-{i}.json").write_text(json.dumps(point))
            row["matches_bf16"] = text == answers["bf16"]
            if current:
                row["matches_q8_0"] = text == answers["q8"]
                later.append(row)
            else:
                row["matches_int4"] = text == answers["int4"]
                earlier.append(row)
    paired.save(old / "chartqa.csv", earlier)
    paired.save(new / "unsloth-chartqa.csv", later)
    return old, new


class JoinTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.root = Path(folder.name)
        cls.baseline, cls.followup = fixture(cls.root)
        cls.first = cls.baseline / "chartqa.csv"
        cls.second = cls.followup / "unsloth-chartqa.csv"
        cls.bits = paired.compare_private(cls.baseline, cls.followup)

    def test_six_variants_without_text_or_duplicate_reference(self):
        self.assertEqual(len(self.bits), 100)
        data = paired.joined(self.first, self.second, self.bits)
        self.assertEqual(len(data), 600)
        expected = {*paired.FIELDS, *("matches_" + k for k in paired.VARIANTS)}
        self.assertTrue(all(set(r) == expected for r in data))
        q8 = [r for r in data if r["variant"] == "q8"]
        self.assertEqual(sum(r["matches_bf16"] == "False" for r in q8), 50)
        self.assertEqual(sum(r["matches_compact"] == "True" for r in q8), 50)
        self.assertTrue(all(r["relaxed"] == "True" for r in q8))
        self.assertTrue(
            all(r["matches_wide"] == "True" for r in data if r["variant"] == "q4")
        )
        path = self.root / "public.csv"
        paired.save(path, data)
        with self.assertRaises(FileExistsError):
            paired.save(path, data)

    def test_malformed_or_contradictory_equality(self):
        original = self.bits["1"]
        for pair in [("bf16", "q8"), ("compact", "wide"), ("compact", "q8")]:
            i = paired.PAIRS.index(pair)
            bad = original[:i] + str(1 - int(original[i])) + original[i + 1 :]
            with self.subTest(pair=pair), self.assertRaises(ValueError):
                paired.joined(self.first, self.second, self.bits | {"1": bad})
        for bad in ["", "0" * 16, "0" * 14 + "x", None]:
            with self.subTest(flags=bad), self.assertRaises(ValueError):
                paired.joined(self.first, self.second, self.bits | {"1": bad})

    def test_reject_different_reference_and_new_columns(self):
        with self.second.open(newline="") as stream:
            source = list(csv.DictReader(stream))
        for field, value in [
            ("server_peak_kib", "777"),
            ("row", "100"),
            ("answer", "private-example"),
            ("matches_q8_0", "False"),
            ("image_sha256", "a" * 64),
        ]:
            changed = self.root / (field + ".csv")
            paired.save(changed, [source[0] | {field: value}, *source[1:]])
            with self.subTest(field=field), self.assertRaises(ValueError):
                paired.joined(self.first, changed, self.bits)

    def test_reject_damaged_private_checkpoint(self):
        path = self.followup / "q4_k_m-0.json"
        saved = path.read_bytes()
        try:
            for override in [{"answer": " 35"}, {"empty": True}, {"prompt_tokens": 40}]:
                path.write_text(json.dumps(json.loads(saved) | override))
                with self.assertRaises(ValueError):
                    paired.compare_private(self.baseline, self.followup)
        finally:
            path.write_bytes(saved)
