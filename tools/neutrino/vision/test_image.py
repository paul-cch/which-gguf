"""Exercise the image requests and the offline runner without downloading a model."""

import base64
import contextlib
import hashlib
import http.server
import io
import json
import socketserver
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bundle
import image


class Vision(unittest.TestCase):
    def test_questions_have_one_control_each(self):
        rows = image.jobs(image.arguments(["--suite"]))
        self.assertEqual(len(rows), 20)
        self.assertEqual(len({row[2] for row in rows[:16]}), 16)
        self.assertEqual(
            [row[0] for row in rows[16:]],
            ["without-color", "without-shape", "without-digits", "without-bars"],
        )
        for i, (_, text, control, answer) in enumerate(rows[16:]):
            self.assertIsNone(control)
            self.assertIsNone(answer)
            unpaired = image.payload(text, None, 12)
            for _, question, picture, expected in rows[i * 4 : i * 4 + 4]:
                data = image.payload(question, picture, 12)
                self.assertEqual(data["temperature"], 0)
                self.assertIs(data["cache_prompt"], False)
                part = data["messages"][0]["content"].pop(0)
                kind, encoded = part["image_url"]["url"].split(",", 1)
                self.assertEqual(kind, "data:image/png;base64")
                self.assertEqual(base64.b64decode(encoded, validate=True), picture)
                self.assertEqual(data, unpaired)
                self.assertNotIn(expected, question.lower())

    def test_command_is_cpu_only_and_arguments_are_separate(self):
        cmd = image.command("test-bin", "a path", "p name", "/tmp/n.sock", 2)

        def value(key):
            return cmd[cmd.index(key) + 1]

        self.assertEqual(value("--host"), "/tmp/n.sock")
        self.assertEqual(value("-m"), "a path")
        self.assertEqual(value("--mmproj"), "p name")
        self.assertIn("--offline", cmd)
        self.assertEqual(value("--device"), "none")
        self.assertEqual(value("--cache-ram"), "0")
        self.assertEqual(value("--image-max-tokens"), "256")
        self.assertEqual(value("--chat-template-kwargs"), '{"add_generation_prompt":false}')

    def test_reject_ambiguous_or_empty_requests(self):
        cases = [
            [],
            ["--example", "17"],
            ["--example", "0"],
            ["--check", "a.png"],
            ["--suite", "--max-tokens", "13"],
            ["--threads", "0", "--check"],
            ["a", "  "],
            ["a", "ok", "--max-tokens", "513"],
            ["a", "Ω" * 501],
        ]
        for args in cases:
            with (
                self.subTest(args=args),
                self.assertRaises(SystemExit),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                image.arguments(args)

    def test_image_validation_and_defaults(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "not-a-url"
            path.write_bytes(b"file://another-file")
            with self.assertRaises(ValueError):
                image.read_image(path)
            path.write_bytes(b"\xff\xd8\xff" + b"x" * 10)
            with patch.object(image, "IMAGE_LIMIT", 4), self.assertRaises(ValueError):
                image.read_image(path)
            args = image.arguments([str(path), "One number?"])
            self.assertEqual(args.max_tokens, 128)
            self.assertEqual(image.jobs(args)[0][2], path.read_bytes())
            self.assertEqual(image.image_type(path.read_bytes()), "image/jpeg")
            self.assertEqual(image.arguments(["--suite"]).max_tokens, 12)

    def test_bundle_rejects_changed_manifest_and_changed_member(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work).resolve()
            server = root / "bin/llama-server"
            server.parent.mkdir()
            server.write_bytes(b"not an executable")
            server.chmod(0o700)
            manifest = root / "SHA256SUMS"
            manifest.write_text(f"{image.digest(server)}  bin/llama-server\n")
            with self.assertRaises(ValueError):
                image.check_bundle(root)
            record = manifest.stat().st_size, image.digest(manifest)
            with patch.dict(image.PINS, {"SHA256SUMS": record}):
                self.assertEqual(image.check_bundle(root), server)
                server.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    image.check_bundle(root)
                manifest.write_text(f"{image.digest(server)}  bin/llama-server\n")
                with self.assertRaises(ValueError):
                    image.check_bundle(root)

    def test_local_socket_handles_a_real_post(self):
        received = []

        class Server(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                received.append(
                    (self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                )
                self.send_response(200)
                self.end_headers()
                self.wfile.write(
                    json.dumps(
                        {
                            "choices": [
                                {"message": {"content": " Green\n"}, "finish_reason": "stop"}
                            ],
                            "usage": {
                                "prompt_tokens": 75,
                                "completion_tokens": 3,
                                "prompt_tokens_details": {"cached_tokens": 0},
                            },
                        }
                    ).encode()
                )

        with tempfile.TemporaryDirectory(dir="/tmp") as work:
            addr = Path(work) / "test.sock"
            with socketserver.UnixStreamServer(str(addr), Server) as server:
                server.timeout = 3
                reader = threading.Thread(target=server.handle_request)
                reader.start()
                task = image.jobs(image.arguments(["--example", "1"]))[0]
                reply = image.answer(addr, *task, 12)
                reader.join(timeout=3)
                self.assertFalse(reader.is_alive())
                self.assertEqual(
                    received, [("/v1/chat/completions", image.payload(task[1], task[2], 12))]
                )
                self.assertTrue(reply["match"])
                self.assertEqual(reply["answer"], " Green\n")

    def test_zipapp_contains_the_same_examples(self):
        with tempfile.TemporaryDirectory() as work:
            p = Path(work) / "vision.pyz"
            bundle.build(p)
            with self.assertRaises(FileExistsError):
                bundle.build(p)
            command = (
                "import sys,zipimport,hashlib; "
                "loader=zipimport.zipimporter(sys.argv[1]); "
                "ns={'__name__':'test_zip','__loader__':loader}; "
                "exec(loader.get_code('__main__'),ns); "
                "print(hashlib.sha256(b''.join(r[2] or b'' for r in ns['cases']())).hexdigest())"
            )
            output = subprocess.check_output(
                [sys.executable, "-I", "-c", command, str(p)], cwd=work
            )
            expected = hashlib.sha256(b"".join(row[2] or b"" for row in image.cases()))
            self.assertEqual(output.decode().strip(), expected.hexdigest())


if __name__ == "__main__":
    unittest.main()
