"""Small end-to-end checks for the streaming converter. No network access."""

import hashlib
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import convert
import requests


class StreamTest(unittest.TestCase):
    def test_interruption_after_partial_row(self):
        buf = bytes(range(37))
        calls = []

        @contextmanager
        def get(session, url, headers, **kwargs):
            del session, url, kwargs
            calls.append(headers)
            response = requests.Response()
            if len(calls) == 1:
                response.status_code = 200

                def broken(size):
                    del size
                    yield buf[:14]
                    yield buf[14:22]
                    raise requests.ConnectionError("Interrupted")

                response.iter_content = broken
            else:
                response.status_code = 206
                response.headers["Content-Range"] = "bytes 13-36/37"
                response.iter_content = lambda size: iter((buf[13:17], buf[17:]))
            yield response

        with (
            patch.object(requests.Session, "get", get),
            patch.object(convert.time, "sleep"),
            patch.multiple(convert, HEADER=1, SOURCE=3, LENGTH=37, STEP=4),
        ):
            self.assertEqual(
                list(convert.blocks(None)), [buf[:1], buf[1:13], buf[13:25], buf[25:]]
            )
        self.assertEqual(calls, [{}, {"Range": "bytes=13-"}])

    def test_no_result_name_until_source_verified(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            data = b"test" + bytes(range(24))
            source = folder / "sample.bin"
            source.write_bytes(data)
            digest = hashlib.sha256(data).hexdigest()
            with (
                patch.multiple(
                    convert,
                    HEADER=4,
                    STEP=3,
                    ROWS=6,
                    SOURCE=4,
                    OUTPUT=1,
                    LENGTH=28,
                    FINAL=10,
                    INPUT_SHA=digest,
                ),
                patch.object(convert, "header", lambda h: h),
                patch.object(
                    convert,
                    "convert",
                    lambda b, p: (
                        b[::4],
                        {
                            "empty_blocks": 0,
                            "nonzero": 3,
                            "squares": 2,
                            "error": 1,
                            "decoded": 1,
                        },
                    ),
                ),
            ):
                ok = folder / "ok"
                convert.run(source, ok, source, None)
                self.assertEqual(
                    (ok / convert.TARGET).read_bytes(), data[:4] + data[4::4]
                )
                with self.assertRaises(ValueError):
                    convert.run(source, ok, source, None)
                bad = folder / "bad"
                source.write_bytes(data[:-1] + b"?")
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    convert.run(source, bad, source, None)
                self.assertFalse((bad / convert.TARGET).exists())


if __name__ == "__main__":
    unittest.main()
