"""Public checks for the Nano template report and the offline server client."""

import csv
import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from tools.nemo import cases, check

ROOT = Path(__file__).resolve().parents[1]
INDEX = json.loads((ROOT / "docs/mistral-5-nano/checks.json").read_bytes())


class NanoResults(unittest.TestCase):
    def test_paired_results(self):
        requests = {(r["history"], r["effort"]): r["category"] for r in cases.cases()}
        self.assertEqual(len(requests), 160)
        included = {(r["repo"], r["revision"], r["quant"]): r for r in INDEX["builds"]}
        self.assertEqual(len(included), 31)
        seen = set()
        scores = Counter()
        oracle = {}
        with (ROOT / "data/nemo-prompts.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                key = row["repo_id"], row["revision"], row["quant"]
                build = included[key]
                fixture = row["history"], row["effort"]
                self.assertEqual(requests[fixture], row["category"])
                mode = "override" if row["override_sha256"] else "defaults"
                if mode == "override":
                    self.assertEqual(row["override_sha256"], INDEX["override"])
                self.assertEqual(
                    row["embedded_template_sha256"], build["template"] or ""
                )
                entry = key, fixture, mode
                self.assertNotIn(entry, seen)
                seen.add(entry)
                reference = row["expected_sha256"], row["expected_tokens"]
                self.assertEqual(oracle.setdefault(fixture, reference), reference)
                equal = reference == (row["sha256"], row["tokens"])
                self.assertEqual(row["status"], "match" if equal else "different")
                self.assertEqual(row["first_difference"], "" if equal else "1")
                scores[key, mode] += int(equal)
        self.assertEqual(len(seen), 2 * 31 * 160)
        self.assertEqual(len(set(oracle.values())), 120)
        for key, build in included.items():
            for mode in ("defaults", "override"):
                self.assertEqual(scores[key, mode], build[mode])
        self.assertEqual(sum(r["defaults"] for r in included.values()), 3840)
        self.assertEqual(sum(r["override"] for r in included.values()), 4960)

    def test_header_collision_and_optional_full_hash(self):
        variants = [
            b
            for b in INDEX["builds"]
            if b["header_sha256"] == INDEX["builds"][0]["header_sha256"]
        ]
        self.assertEqual(len(variants), 2)
        self.assertEqual(len({b["parts"][0]["sha256"] for b in variants}), 2)

        def entry(blob):
            return {
                "header_bytes": 4,
                "header_sha256": hashlib.sha256(blob[:4]).hexdigest(),
                "parts": [
                    {"bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}
                ],
            }

        builds = [entry(b"GGUFx"), entry(b"GGUFy"), entry(b"GGUFzz")]
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "private"
            file.write_bytes(b"GGUFy")
            self.assertEqual(check.identify(file, builds), builds[:2])
            self.assertEqual(check.identify(file, builds, True), [builds[1]])
            file.write_bytes(b"other")
            self.assertEqual(check.identify(file, builds), [])

    def test_never_overwrite_an_existing_folder(self):
        with (
            zipfile.ZipFile(io.BytesIO(), "w") as archive,
            tempfile.TemporaryDirectory() as tmp,
        ):
            for name in check.FILES:
                archive.writestr(name, name)
            folder = Path(tmp) / "assets"
            check.extract(archive, folder)
            target = folder / check.TEMPLATE
            target.write_bytes(b"saved work")
            with self.assertRaises(FileExistsError):
                check.extract(archive, folder)
            self.assertEqual(target.read_bytes(), b"saved work")


class Client(unittest.TestCase):
    def setUp(self):
        self.case = {**next(cases.cases()), "tokens": [1, 36, 7]}

    def simulate(self, tokens, count):
        def post(path, body):
            if path == "/tokenize":
                self.assertEqual(
                    body,
                    {"content": "rendered", "add_special": True, "parse_special": True},
                )
                return {"tokens": tokens}
            self.assertEqual(body, self.case["body"])
            if path == "/apply-template":
                return {"prompt": "rendered"}
            self.assertEqual(path, "/v1/chat/completions/input_tokens")
            return {"input_tokens": count}

        return check.compare(post, self.case)

    def test_same_length_is_not_enough(self):
        self.assertEqual(self.simulate([1, 36, 7], 3)["status"], "match")
        self.assertEqual(self.simulate([1, 37, 7], 3)["first_difference"], 1)
        self.assertEqual(self.simulate([1, 36], 2)["first_difference"], 2)
        self.assertEqual(self.simulate([1, 36, 7], 4)["status"], "count_conflict")
        with self.assertRaises(ValueError):
            self.simulate([True, 36, 7], 3)

    def test_loopback_only_and_no_redirects(self):
        for port in (-1, 0, 65536):
            with self.assertRaises(ValueError):
                check.endpoint(port, None, None)
        with patch("http.client.HTTPConnection") as connector:
            connector.return_value.getresponse.return_value.status = 307
            with self.assertRaisesRegex(ValueError, "HTTP 307"):
                check.endpoint(8080, None, None)("/apply-template", self.case["body"])
            connector.assert_called_once_with("127.0.0.1", 8080, timeout=15)
            connector.return_value.request.assert_called_once()
            self.assertNotIn(
                "Authorization", connector.return_value.request.call_args.args[-1]
            )

    def test_rejection_and_full_quick_coverage(self):
        def reject(*_):
            raise check.Rejection

        refs = [{**c, "tokens": [1]} for c in cases.cases()]
        result = check.evaluate(reject, refs, True)
        self.assertEqual(result["matches"], 0)
        self.assertEqual(len({r["category"] for r in result["rows"]}), 5)
        self.assertEqual({r["status"] for r in result["rows"]}, {"rejected"})
        self.assertNotIn("body", json.dumps(result))
        self.assertNotIn("messages", json.dumps(result))


if __name__ == "__main__":
    unittest.main()
