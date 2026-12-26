"""Cross-check the b13638 slot reports, reader and self-contained calculator."""

import base64
import csv
import hashlib
import io
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools/slots"
DATA = ROOT / "data/server-slots"
sys.path.insert(0, str(TOOLS))

import build_slots as build
import check_slots as cli
import probe_slots as ps


class Slots(unittest.TestCase):
    def test_examples_are_real_startup_blocks(self):
        for eg in build.read(DATA / "setup.json")["examples"]:
            direct = eg["api"]
            self.assertEqual(cli.startup(eg["excerpt"]), eg["log"])
            self.assertEqual(
                cli.startup("\x1b[32m" + eg["excerpt"].replace("\n", "\x1b[0m\r\n")),
                eg["log"],
            )
            props = {
                "total_slots": direct["slots"],
                "default_generation_settings": {"n_ctx": direct["slot"]},
            }
            info = {"n_ctx": direct["slot"], "n_ctx_train": direct["train"]}
            models = {"data": [{"meta": info}]}
            self.assertEqual(cli.direct(props, models), direct)
            for key in ["pool", "sequence", "unified"]:
                self.assertIsNone(direct[key])
            for new in [{"is_sleeping": True}, {"role": "router"}]:
                with self.assertRaises(ValueError):
                    cli.direct(props | new, models)
            with self.assertRaises(ValueError):
                cli.direct(props, {"data": models["data"] * 2})
            info["n_ctx"] += 1
            with self.assertRaises(ValueError):
                cli.direct(props, models)

    def test_invalid_or_multiple_sessions(self):
        e = build.read(DATA / "setup.json")["examples"][1]["excerpt"]
        for raw in [
            "",
            e + e,
            e + "llama_context: n_ctx = 8192",
            e.split("srv")[0],
            e.replace("n_slots = 4", "n_slots = 3"),
            e.replace("n_ctx_slot = 2048", "n_ctx_slot = 2049"),
            e.replace("'false'", "'true'"),
            e.replace("n_ctx_slot = 2048", "n_ctx_slot = 0"),
            e.replace("n_ctx_slot = 2048", "n_ctx_slot = false"),
            e + "a" * cli.MAXIMUM,
        ]:
            with self.assertRaises(ValueError):
                cli.startup(raw)
        partial = cli.startup(e.strip().splitlines()[-1])
        for key in ["pool", "sequence", "train"]:
            self.assertIsNone(partial[key])
        self.assertIs(partial["unified"], False)
        for value in [False, True, 0, "4", -1, 200.5, 2**31]:
            with self.assertRaises(ValueError):
                cli.limit(value)

    def test_reader_does_not_send_credentials_or_follow_redirects(self):
        with patch.object(cli.http.client, "HTTPConnection") as construct:
            conn = construct.return_value
            response = conn.getresponse.return_value
            response.status = 302
            with self.assertRaisesRegex(ValueError, "HTTP 302"):
                cli.read_endpoint(8181, "/props")
            construct.assert_called_once_with("127.0.0.1", 8181, timeout=10)
            conn.request.assert_called_once_with("GET", "/props")
            conn.close.assert_called_once()
            response.read.assert_not_called()
            response.status = 200
            response.read.return_value = b"{}"
            self.assertEqual(cli.read_endpoint(8181, "/v1/models"), {})
            response.read.assert_called_once_with(cli.MAXIMUM + 1)

    def test_cli_stdin_only_outputs_configuration(self):
        eg = build.read(DATA / "setup.json")["examples"][0]
        marker = b"private-test-prompt"
        command = [sys.executable, "-IB", TOOLS / "check_slots.py", "--log", "-"]
        raw = b"\xef\xbb\xbf" + marker + b"\n" + eg["excerpt"].encode()
        out = subprocess.run(
            command + ["--json"], input=raw, capture_output=True, check=True
        )
        self.assertEqual(json.loads(out.stdout), eg["log"])
        self.assertFalse(out.stderr)
        text = subprocess.check_output(command + ["--reply", "512"], input=raw)
        self.assertNotIn(marker, text)
        self.assertIn(b"7,679 input tokens", text)
        self.assertIn(b"1,535 input tokens each", text)
        for invalid in [marker + b"\xff", marker, raw + raw]:
            result = subprocess.run(
                command, input=invalid, capture_output=True, check=False
            )
            self.assertEqual(result.returncode, 2)
            self.assertFalse(result.stdout)
            self.assertNotIn(marker, result.stderr)

    def test_recorded_limits_and_allocations(self):
        script, table = build.verify()
        self.assertEqual(script, (build.WEB / "runs.js").read_text(encoding="utf-8"))
        self.assertEqual(table.encode(), (DATA / "server-slots.csv").read_bytes())
        rows = list(csv.DictReader(io.StringIO(table)))
        self.assertEqual(len(rows), 48)
        self.assertEqual(sum(int(row["slots"]) for row in rows), 168)
        self.assertTrue(all(x["flags"].startswith("llama-server ") for x in rows))
        for row in rows:
            self.assertEqual(row["model"], ps.FILES[row["file_sha256"]])
            mem = 180 if row["model"] == "SmolLM2 135M" else 96
            self.assertAlmostEqual(
                float(row["kv_mib"]), mem * int(row["pool"]) / 8192, delta=0.0051
            )
            self.assertEqual(
                float(row["state_mib"]) > 0, row["model"] == "Qwen3.5 0.8B"
            )
        auto, split, shared = rows[:3]
        self.assertEqual(
            [x["slot"] for x in [auto, split, shared]], ["8192", "2048", "8192"]
        )

    def test_offline_csp_pins_both_bundles(self):
        html = build.offline()
        self.assertIn("connect-src 'none'", html)
        self.assertNotRegex(
            html, r'<script [^>]*src=|href="\.\./|<link rel="stylesheet"'
        )
        for tag in ("style", "script"):
            blocks = re.findall(f"<{tag}>(.*?)</{tag}>", html, re.DOTALL)
            self.assertEqual(len(blocks), 1)
            digest = hashlib.sha256(blocks[0].encode()).digest()
            encoded = base64.b64encode(digest).decode()
            self.assertIn(f"{tag}-src 'sha256-{encoded}'", html)


if __name__ == "__main__":
    unittest.main()
