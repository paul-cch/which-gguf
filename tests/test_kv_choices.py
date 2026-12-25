"""Tiny stand-ins exercise the local workflow without downloading text or loading a model."""

from __future__ import annotations

import io
import json
import tarfile
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

from tools.cache_study import choices_bundle as bundle
from tools.cache_study import kv_choices as quiz


def log(n, cache, lanes):
    key, _, value = cache.partition(":")
    prefix = f"items={n} vocabulary=1000 decode={n * 4} targets={n * 2} longest=3\n"
    params = {
        "n_seq_max": lanes,
        "n_ctx": 256 * lanes,
        "n_ctx_seq": 256,
        "n_batch": 128,
        "n_ubatch": 128,
        "flash_attn": "enabled",
        "kv_unified": "false",
    }
    return (
        prefix
        + "".join(f"llama_context: {k} = {v}\n" for k, v in params.items())
        + f"llama_kv_cache: size = 1.00 MiB (256 cells), K ({key}): 0.50 MiB, V ({value or key}): 0.50 MiB\n"
        f"done batches={2 * n} decoded={n * 4} scored={2 * n}\n"
    )


class TestChoices(unittest.TestCase):
    def test_incomplete_or_wrong_cache_records_cannot_produce_a_result(self):
        raw = log(24, "q4_0", 8)
        self.assertEqual(quiz.validate(raw, "q4_0", 8, 24)["decoded"], 96)
        for old, new in (
            ("q4_0", "q8_0"),
            ("scored=48", "scored=46"),
            ("enabled", "disabled"),
            ("false", "true"),
            ("done batches", "stopped"),
            ("vocabulary=1000", "vocabulary=0"),
        ):
            with self.assertRaises(ValueError):
                quiz.validate(raw.replace(old, new, 1), "q4_0", 8, 24)
        with self.assertRaises(ValueError):
            quiz.validate(raw + raw, "q4_0", 8, 24)

    def test_quick_mode_keeps_the_two_directions_of_a_tie(self):
        rows = {k: {i: (2, 2, 1, 1.0) for i in range(48)} for k in quiz.FORMATS}
        rows[quiz.Q8][2] = (2, 2, 1, -1.0)
        rows[quiz.Q8][3] = (2, 2, 1, -1.0)
        rows[quiz.Q4][1] = (2, 2, 1, 0.0)
        results = quiz.quick_summary(rows, [1, 2] * 24)["overall"]
        self.assertEqual([x["correct"] for x in results], [24] * 4)
        self.assertEqual((results[1]["gained"], results[1]["lost"]), ([3], [2]))
        self.assertEqual(results[2]["ties"], [1])
        self.assertEqual(results[3]["changed"], 2)
        del rows[quiz.Q8][11]
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            quiz.quick_summary(rows, [1, 2] * 24)

    def test_no_csv_fallback_or_silent_network_request(self):
        with (
            tempfile.TemporaryDirectory() as td,
            patch("urllib.request.urlopen") as fetch,
        ):
            p = Path(td) / "test.csv"
            p.write_bytes(b"X" * quiz.CSV_SIZE)
            with self.assertRaisesRegex(ValueError, "pinned"):
                quiz.inputs(p)
            fetch.assert_not_called()
            fetch.return_value = io.BytesIO(b"X" * (quiz.CSV_SIZE + 1))
            with self.assertRaisesRegex(ValueError, "pinned"):
                quiz.inputs(None)
            fetch.assert_called_once_with(quiz.URL, timeout=30)

    def test_reject_ambiguous_source_and_existing_reports(self):
        with tempfile.TemporaryDirectory() as td, redirect_stderr(io.StringIO()):
            target = Path(td) / "results.json"
            target.write_bytes(b"existing")
            for flags in (
                [],
                ["--download", "--csv", "x"],
                ["--download", "--out", str(target)],
                ["--download", "--inspect", "--out", "new.json"],
                ["--csv", "x", "--threads", "0"],
            ):
                with self.assertRaises(SystemExit):
                    quiz.cli(["model.gguf", *flags])
            self.assertEqual(target.read_bytes(), b"existing")

    def test_synthetic_full_run_has_19_passes_and_no_paths_or_sentences(self):
        calls = []
        data = [f"private-{i}\toption2\tending\n".encode() for i in range(1267)]
        labels = [1 + i % 2 for i in range(1267)]

        def fake(args, env, work, prompt, fmt, lanes, target):
            lines = prompt.read_text().splitlines()
            n = len(lines)
            if target != "--inspect":
                ids = [int(x.split("\t")[0].split("-")[1]) for x in lines]
                calls.append((ids, fmt, lanes))
                text = "item\tchoice\tprefix\ttargets\tnll\n"
                for i, item in enumerate(ids):
                    first = (
                        labels[item]
                        if fmt.split(":")[0] != quiz.Q4
                        else 3 - labels[item]
                    )
                    for side in (1, 2):
                        text += f"{i}\t{side}\t2\t1\t{1 if first == side else 3}\n"
                target.write_text(text)
            return log(n, fmt, lanes)

        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(quiz, "inputs", return_value=(data, labels)),
            patch.object(quiz, "call", side_effect=fake),
            patch.object(quiz, "runtime", return_value=("0" * 64, {})),
            patch.object(quiz, "platform_check"),
            redirect_stderr(io.StringIO()),
        ):
            root = Path(td)
            model = root / "private-model.gguf"
            model.write_bytes(b"GGUF" + bytes(256))
            for part in ("wino-score", *quiz.LIBS):
                (root / part).write_bytes(b"fixture")
            flags = [
                str(model),
                "--full",
                "--csv",
                "local",
                "--runtime",
                td,
                "--binary",
                str(root / "wino-score"),
            ]
            result = quiz.run(quiz.cli(flags), root)
            self.assertEqual(
                calls, [(quiz.wino.indices(i), f, n) for i, f, n in quiz.wino.TESTS]
            )
            self.assertEqual(
                [row["correct"] for row in result["overall"]], [1267, 1267, 0, 0]
            )
            self.assertEqual(result["serial_f16"]["changed"], 0)
            self.assertEqual(result["overall"][3]["lost"], list(range(1267)))
            self.assertNotIn("private-", json.dumps(result))
            self.assertNotIn(td, json.dumps(result))

            calls.clear()
            mixed = quiz.run(quiz.cli([*flags, "--mixed"]), root)
            self.assertEqual(mixed["schema"], 2)
            self.assertEqual(
                mixed["kv_mib"], {fmt: [1.0] for fmt in quiz.MIXED.values()}
            )
            self.assertEqual(
                calls,
                [
                    (quiz.wino.indices(i), quiz.MIXED[f], n)
                    for i, f, n in quiz.wino.TESTS
                ],
            )
            self.assertEqual(
                [x["correct"] for x in mixed["overall"]], [1267, 1267, 0, 0]
            )
            self.assertEqual(mixed["overall"][3]["lost"], list(range(1267)))
            for group in [mixed["overall"], *mixed["blocks"]]:
                self.assertEqual(group[3]["cache"], "q4_0:q8_0")
                self.assertEqual(group[3]["reference"], "q8_0:q4_0")
                self.assertEqual(group[2]["reference"], "f16")
                self.assertEqual(group[1]["cache"], "q8_0:q4_0")

    def test_mixed_scorer_rejects_reversed_or_ignored_flags(self):
        raw = log(48, "q8_0:q4_0", 8)
        self.assertEqual(quiz.validate(raw, "q8_0:q4_0", 8, 48)["items"], 48)
        self.assertEqual(quiz.memory_mib(raw + raw), [1.0, 1.0])
        with self.assertRaisesRegex(ValueError, "Missing KV"):
            quiz.memory_mib(raw + "llama_kv_cache: size = unknown")
        for fmt in ("q4_0:q8_0", "q4_0", "q8_0", "f16", "q8_0:other"):
            with self.assertRaises(ValueError):
                quiz.validate(raw, fmt, 8, 48)
        argv = ["model.gguf", "--csv", "file.csv"]
        self.assertEqual(quiz.cli(argv).binary.name, "wino-score")
        self.assertEqual(quiz.cli([*argv, "--mixed"]).binary.name, "wino-score-mixed")

    def test_distribution_has_stable_bytes_modes_and_relative_paths(self):
        contents = {
            "kv-choices": b"run",
            "bin/wino-score": b"helper",
            "src/source.py": b"source",
        }
        data = bundle.archive(contents)
        self.assertEqual(data, bundle.archive(dict(reversed(list(contents.items())))))
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
            for name, expected in contents.items():
                member = archive.getmember("kv-choices/" + name)
                self.assertTrue(member.isfile())
                self.assertEqual(archive.extractfile(member).read(), expected)
                self.assertEqual(member.mode, 0o644 if name.endswith(".py") else 0o755)
        with self.assertRaises(ValueError):
            bundle.archive({"../unsafe": b"bad"})


if __name__ == "__main__":
    unittest.main()
