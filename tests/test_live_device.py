"""The live device path reads public metadata only and fails closed on uncertain plans."""

import argparse
import contextlib
import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import ClassVar
from unittest.mock import patch

import which_gguf_device as planner
import which_gguf_hub as hub

REV = "a" * 40
REPO = "example/Tiny-GGUF"
PATH = "model-Q4_K_M.gguf"
FIRST = "q/model-Q4_K_M-00001-of-00002.gguf"
LAST = FIRST.replace("00001", "00002")


def item(name, size):
    return {"rfilename": name, "size": size, "lfs": {"size": size, "sha256": "b" * 64}}


def manifest(*files):
    return {"id": REPO, "sha": REV, "private": False, "gated": False, "siblings": list(files)}


def uint(name, value):
    return hub.field(name, 4, struct.pack("<I", value))


def tiny(index=0, parts=1, second_offset=4096, token="hidden string", duplicate=False):
    fields = []
    if not index:
        fields = [
            hub.text("general.architecture", "llama"),
            uint("llama.block_count", 1),
            uint("llama.context_length", 4096),
            uint("llama.embedding_length", 32),
            uint("llama.vocab_size", 32),
            hub.text("tokenizer.chat_template", token),
        ]
    if parts != 1:
        fields.extend(
            [
                hub.field("split.no", 2, struct.pack("<H", index)),
                hub.field("split.count", 2, struct.pack("<H", parts)),
                hub.field("split.tensors.count", 5, struct.pack("<i", 2)),
            ]
        )
    # The first file of this test split has no tensors or trailing padding.
    nt = 2 if parts == 1 or index else 0
    data = struct.pack("<4sIQQ", b"GGUF", 3, nt, len(fields)) + b"".join(fields)
    if not nt:
        return data
    for name, delta in [
        ("token_embd.weight", 0),
        ("token_embd.weight" if duplicate else "blk.0.q.weight", second_offset),
    ]:
        data += hub.string(name) + struct.pack("<I2QIQ", 2, 32, 32, 0, delta)
    return data.ljust(hub.padded(len(data), 32), b"\0") + bytes(8192)


class Reply(io.BytesIO):
    def __init__(self, status, data, **headers):
        super().__init__(data)
        self.status = status
        self.headers = headers
        self.reads = 0

    def getheader(self, key, default=None):
        return self.headers.get(key, default)

    def read(self, n=-1):
        self.reads += 1
        return super().read(n)


class HubTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"HF_HUB_OFFLINE": "0", "HF_TOKEN": "private-token"})
        env.start()
        self.addCleanup(env.stop)

    def test_complete_set_from_a_later_part_at_exact_revision(self):
        path = f"https://huggingface.co/{REPO}/resolve/{REV}/{LAST}?download=true#discard"
        target = hub.parse_target(path)
        doc = manifest(item(FIRST, 5000), item(LAST, 10000))
        self.assertEqual(hub.parse_target(f"hf://models/{REPO}@{REV}/{LAST}"), target)
        self.assertEqual([x["path"] for x in hub.choose(doc, target)["parts"]], [FIRST, LAST])
        self.assertEqual(
            hub.choose(doc, hub.parse_target(REPO + ":Q4_K_M")), hub.choose(doc, target)
        )
        for change in (
            {"sha": "b" * 40},
            {"private": True},
            {"gated": "auto"},
            {"siblings": [item(LAST, 10000)]},
        ):
            with self.assertRaises(ValueError):
                hub.choose({**doc, **change}, target)
        with self.assertRaises(ValueError):
            hub.choose(
                manifest(item(FIRST, 5000), item(LAST, 10000), item(PATH, 6500)),
                hub.parse_target(REPO + ":Q4_K_M"),
            )
        self.assertEqual(hub.quant("q/foo-UD-Q4_K_XL.gguf"), "UD-Q4_K_XL")

    def test_bad_locations_and_offline_modes_cannot_make_requests(self):
        with patch.object(hub.http.client, "HTTPSConnection") as request:
            for location in (
                "file:///tmp/" + PATH,
                "http://huggingface.co/" + REPO + "/blob/main/" + PATH,
                "https://example.net/" + PATH,
                "https://user@huggingface.co/" + REPO + "/blob/main/" + PATH,
                f"hf://{REPO}/../{PATH}",
                f"hf://{REPO}/mmproj-Q8_0.gguf",
                f"hf://{REPO}/draft/one.gguf",
                f"hf://{REPO}/PLE/table.gguf",
                f"hf://{REPO}/bad;name.gguf",
            ):
                with self.subTest(location=location), self.assertRaises(ValueError):
                    hub.load(location)
            with patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}), self.assertRaises(ValueError):
                hub.load(REPO + ":Q4_K_M")
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                planner.main(["--hub", REPO + ":Q4_K_M", "--offline", "--binary", sys.executable])
            request.assert_not_called()

    def test_no_full_download_or_untrusted_redirect(self):
        expected = {"Content-Range": "bytes 0-23/9000", "Content-Length": "24"}
        for rep in [
            Reply(200, b"whole"),
            Reply(206, b"", **{"Content-Range": "bytes 0-23/9000"}),
            Reply(206, b"", **{**expected, "Content-Encoding": "gzip"}),
            Reply(206, b"", **{**expected, "Content-Range": "bytes 0-23/9001"}),
            Reply(206, b"", **{**expected, "Content-Length": "25"}),
            Reply(302, b"", Location="https://cdn.hf.co.other.example/a"),
        ]:
            with patch.object(hub.http.client, "HTTPSConnection") as connection:
                connection.return_value.getresponse.return_value = rep
                with (
                    self.assertRaises(ValueError),
                    hub.response(hub.HUB + "/model", size=9000, limit=24) as stream,
                ):
                    stream.read()
                self.assertEqual(rep.reads, 0)
                connection.assert_called_once()

    def test_anonymous_pinned_split_and_sanitized_metadata(self):
        first = tiny(0, 2, token="secret" * 900)
        second = tiny(1, 2)
        doc = manifest(item(FIRST, len(first)), item(LAST, len(second)))
        files = {FIRST: first, LAST: second}
        requests = []

        class Connection:
            def __init__(self, host, timeout):
                assert host == "huggingface.co"

            def request(self, method, path, headers):
                requests.append((method, path, headers))

            def getresponse(self):
                method, url, headers = requests[-1]
                assert method == "GET"
                if url.startswith("/api/"):
                    return Reply(200, json.dumps(doc).encode())
                path = url.split("/resolve/" + REV + "/")[1]
                body = files[path]
                x, y = map(int, headers["Range"].split("=")[1].split("-"))
                assert y - x + 1 < len(body)
                return Reply(
                    206,
                    body[x : y + 1],
                    **{
                        "Content-Range": f"bytes {x}-{y}/{len(body)}",
                        "Content-Length": str(y - x + 1),
                    },
                )

            def close(self):
                pass

        with patch.object(hub.http.client, "HTTPSConnection", Connection):
            doc, templates = hub.load(f"https://huggingface.co/{REPO}/blob/main/{LAST}?key=secret")
        self.assertEqual(
            [h.get("Range") for _, _, h in requests],
            [None, "bytes=0-23", f"bytes=24-{len(first) - 1}", f"bytes=0-{len(second) // 2 - 1}"],
        )
        self.assertEqual(doc["tensors"], 2)
        self.assertEqual(doc["parts"][0]["payload_bytes"], 0)
        self.assertEqual(doc["parts"][1]["payload_bytes"], 8192)
        for label in ("private-token", "secret", "Authorization", "Cookie", "chat_template"):
            self.assertNotIn(label, repr((requests, doc, templates)))
        self.assertIn(b"no_vocab", b"".join(templates.values()))

    def test_sizes_and_tensor_directory_checked_before_creating_sparse_files(self):
        for body in (
            tiny(second_offset=299),
            tiny(duplicate=True),
            tiny()[:-400],
            tiny() + bytes(500),
            b"GGUF" + bytes(500),
        ):
            with self.assertRaises(ValueError):
                hub.read_part(
                    io.BytesIO(body),
                    len(body) // 2,
                    time.monotonic() + 2,
                    {"parts": [{"bytes": len(body)}]},
                    0,
                    set(),
                )
        with self.assertRaises(ValueError):
            hub.read_part(
                io.BytesIO(tiny()),
                32,
                time.monotonic() + 1,
                {"parts": [{"bytes": len(tiny())}]},
                0,
                set(),
            )


class PlanTests(unittest.TestCase):
    HOST: ClassVar[dict] = {
        "name": "Host",
        "kind": "host",
        "self": 85,
        "model": 60,
        "context": 20,
        "compute": 5,
    }
    EXTRA: ClassVar[dict] = {
        "name": "CPU_REPACK",
        "kind": "buffer_type",
        "self": 10,
        "model": 10,
        "context": 0,
        "compute": 0,
    }

    def event(self):
        return (
            json.dumps(
                {
                    "type": "fit_memory_breakdown",
                    "data": {"rows": [self.HOST, self.EXTRA], "unit": "MiB"},
                },
                separators=(",", ":"),
            ).encode()
            + b"\n"
        )

    def test_interleaved_event_and_partial_host_row(self):
        for form in (b"Host ", b"Vulkan0 0 ", b"CUDA0 288 1 32 "):
            self.assertEqual(
                planner.parse_report(form + self.event() + b"20 5 \n"), [self.HOST, self.EXTRA]
            )
        with self.assertRaises(ValueError):
            planner.parse_report(self.event() + b"Host " + self.event())

    def test_repeated_last_event_requires_a_complete_matching_print(self):
        report = self.event()
        plain = b"Host 60 20 5 \n"
        self.assertEqual(planner.parse_report(plain + report * 2), [self.HOST, self.EXTRA])
        changed_extra = report.replace(b'"self":10,"model":10', b'"self":11,"model":11')
        self.assertNotEqual(changed_extra, report)
        for ambiguous in (
            report * 2, plain + report * 3, plain + report + changed_extra,
            b"Host 60 20 4 \n" + report * 2,
            b"CUDA0 99 0 1 \n" + plain + report * 2,
            plain + report + b"\n" + report,
        ):
            with self.assertRaises(ValueError):
                planner.parse_report(ambiguous)

    def test_flush_fallback_requires_the_same_plan_and_complete_extra_rows(self):
        args = argparse.Namespace(
            kv="q8_0/q4_0", device="none", cpu_moe=False, no_kv_offload=False, context=8192
        )
        incomplete = subprocess.CompletedProcess(
            [], 0, b'{"type":"log","msg":"example"}\nHost 60 20 5 \n'
        )
        for flags, success in [
            (b"-c 8192 -ngl 0", True),
            (b"-c 8192 -ngl 1", False),
            (b"-c 4096 -ngl 0", False),
        ]:
            final = subprocess.CompletedProcess([], 0, self.event() + flags + b"\n")
            with (
                patch.object(planner.time, "monotonic", side_effect=[0, 3]),
                patch.object(planner.subprocess, "run", side_effect=[incomplete] * 5 + [final]) as run,
            ):
                if success:
                    self.assertEqual(
                        planner.probe("fit", "sizing.gguf", args, "0")["rows"],
                        [self.HOST, self.EXTRA],
                    )
                else:
                    with self.assertRaises(ValueError):
                        planner.probe("fit", "sizing.gguf", args, "0")
                self.assertIn("--fit-target", run.call_args.args[0])
        with self.assertRaises(ValueError):
            planner.check_flushed(
                b"Host 60 20 4 \n", b"-c 8192 -ngl -2\n", [self.HOST], 8192, "all"
            )

    def test_save_is_utf8_and_never_overwrites(self):
        report = {"runs": [], "test": "readable"}
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(planner, "run", return_value=report) as run,
        ):
            path = Path(d) / "fit.json"
            args = ["--file", "model.gguf", "--json", "--save", str(path)]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(planner.main(args), 0)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), report)
            path.write_text("unchanged", encoding="utf-8")
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                planner.main(args)
            self.assertEqual(run.call_count, 1)
            self.assertEqual(path.read_bytes(), b"unchanged")
