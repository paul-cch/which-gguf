"""Ask Neutrino-2 about a local image on Linux or replay the 16-image check.

Run from the extracted neutrino-linux-avx2 directory. This tool uses only
local files. See README.md for the two required GGUFs and license terms.
"""

import argparse
import base64
import contextlib
import hashlib
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

CREDIT = "Powered by Neutrino, Fermion Research"
MODEL = "Neutrino-2-Trellis.gguf"
PROJECTOR = "mmproj-Inkling-2-Mini-Q8_0.gguf"
PINS = {
    MODEL: (5230688960, "5fcc2171c2c6ac803b92b3c230434cf41f069fe214894e3435fcc9ada38f795f"),
    PROJECTOR: (345910944, "233287272ec5ac39b4168677aba54a4c024f202410f5629fac1830e1059f8abb"),
    "SHA256SUMS": (2420, "f938e2fe483e8284edd56a111754999377ad3c42ab162c8c714d9a576b14ceb1"),
}
CASES_SHA256 = "b576c909878e6195a3b7431a5a2d4ec85296f0de66ae95d62daf064f567a7091"
IMAGE_LIMIT = 8 * 1024 * 1024
REPLY_LIMIT = 1024 * 1024


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def verified(path, name):
    length, wanted = PINS[name]
    if not path.is_file() or path.stat().st_size != length:
        raise ValueError(f"Expected {name} ({length:,} bytes). Check the path and download.")
    if digest(path) != wanted:
        raise ValueError(f"SHA-256 mismatch for {name}. Check the revision.")
    return path.resolve(strict=True)


def check_bundle(root):
    """Pin the release manifest before using any filenames or digests in it."""
    sums = verified(root / "SHA256SUMS", "SHA256SUMS")
    for line in sums.read_text(encoding="ascii").splitlines():
        expected, name = line.split("  ", 1)
        path = root / name
        if not path.is_file() or path.resolve() != path or digest(path) != expected:
            raise ValueError(
                f"Check {name}. Extract the verified CPU release in a fresh directory."
            )
    server = root / "bin/llama-server"
    if not os.access(server, os.X_OK):
        raise ValueError("The bundled llama-server must be executable.")
    return server


def check_cpu():
    if sys.platform != "linux" or os.uname().machine != "x86_64":
        raise ValueError("This release requires Linux on an x86-64 CPU.")
    flags = next(
        (
            line.split()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("flags")
        ),
        (),
    )
    missing = {"avx", "avx2", "fma", "f16c", "sse4_2"}.difference(flags)
    if missing:
        raise ValueError("CPU features required: " + ", ".join(sorted(missing)))


def fixture(name):
    if getattr(globals().get("__loader__"), "archive", None):
        with zipfile.ZipFile(__loader__.archive) as archive:
            return archive.read("cases/" + name)
    root = Path(__file__).resolve().parents[3]
    return (root / "docs/neutrino-cpu/vision/cases" / name).read_bytes()


def cases():
    raw = fixture("cases.json")
    if hashlib.sha256(raw).hexdigest() != CASES_SHA256:
        raise ValueError("The example manifest differs from the tested version.")
    spec = json.loads(raw)
    for row in spec["images"]:
        image = fixture(row["file"])
        if hashlib.sha256(image).hexdigest() != row["sha256"]:
            raise ValueError(f"Checksum mismatch for example {row['file']}.")
        yield row["file"][:2], spec["prompts"][row["task"]], image, row["expected"]
    for task, prompt in spec["prompts"].items():
        yield "without-" + task, prompt, None, None


def read_image(path):
    if not path.is_file() or path.stat().st_size > IMAGE_LIMIT:
        raise ValueError("Choose a local PNG or JPEG up to 8 MiB.")
    with path.open("rb") as stream:
        image = stream.read(IMAGE_LIMIT + 1)
    if len(image) > IMAGE_LIMIT:
        raise ValueError("Image exceeds 8 MiB.")
    image_type(image)
    return image


def image_type(data):
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    raise ValueError("Use a trusted local PNG or JPEG image.")


def payload(prompt, image, limit):
    content = []
    if image is not None:
        data = base64.b64encode(image).decode("ascii")
        url = f"data:{image_type(image)};base64,{data}"
        content.append({"type": "image_url", "image_url": {"url": url}})
    content.append({"type": "text", "text": prompt})
    return {
        "model": "local-gguf",
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "seed": 42,
        "max_tokens": limit,
        "stream": False,
        "cache_prompt": False,
    }


class LocalConnection(http.client.HTTPConnection):
    """The HTTP client only connects to the private Unix socket."""

    def __init__(self, path, timeout):
        super().__init__("localhost", timeout=timeout)
        self.path = os.fspath(path)

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


def request(address, route, body=None, timeout=3600):
    with contextlib.closing(LocalConnection(address, timeout)) as conn:
        if body is None:
            conn.request("GET", route)
        else:
            conn.request(
                "POST",
                route,
                json.dumps(body, separators=(",", ":")),
                {"Content-Type": "application/json"},
            )
        response = conn.getresponse()
        data = response.read(REPLY_LIMIT + 1)
        if response.status != 200:
            raise RuntimeError(f"Local server returned HTTP {response.status} for {route}.")
        if len(data) > REPLY_LIMIT:
            raise RuntimeError("The local server response exceeded 1 MiB.")
        return json.loads(data)


def command(server, model, projector, address, threads):
    n = str(threads)
    return [
        str(server),
        "--host",
        str(address),
        "-m",
        str(model),
        "--alias",
        "local-gguf",
        "--offline",
        "--no-webui",
        "--no-warmup",
        "--no-repack",
        "--load-mode",
        "mmap",
        "--fit",
        "off",
        "--device",
        "none",
        "-ngl",
        "0",
        "-np",
        "1",
        "-c",
        "2048",
        "-b",
        "512",
        "-ub",
        "128",
        "-t",
        n,
        "-tb",
        n,
        "--poll",
        "0",
        "--poll-batch",
        "0",
        "-fa",
        "on",
        "-ctk",
        "f16",
        "-ctv",
        "f16",
        "--reasoning",
        "off",
        "--cache-ram",
        "0",
        "--chat-template-kwargs",
        '{"add_generation_prompt":false}',
        "--mmproj",
        str(projector),
        "--no-mmproj-offload",
        "--image-max-tokens",
        "256",
    ]


def ready(proc, address):
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"Server stopped during loading (exit {proc.returncode}). "
                "Check available RAM and the Linux requirements."
            )
        if address.is_socket():
            try:
                if request(address, "/health", timeout=5).get("status") == "ok":
                    break
            except (OSError, RuntimeError, http.client.HTTPException):
                pass
        time.sleep(0.25)
    else:
        raise TimeoutError("The local server did not start in 15 minutes.")
    if not request(address, "/props", timeout=15).get("modalities", {}).get("vision"):
        raise RuntimeError("The server did not enable image input.")


@contextlib.contextmanager
def serve(server, model, projector, threads):
    # A short, fixed parent avoids the Unix socket path limit and commas in --host.
    with tempfile.TemporaryDirectory(prefix="neutrino-", dir="/tmp") as work:
        address = Path(work) / "image.sock"
        env = {
            "HOME": work,
            "PATH": "/usr/bin:/bin",
            "LC_ALL": "C.UTF-8",
            "HF_HUB_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "OMP_NUM_THREADS": str(threads),
            "OMP_WAIT_POLICY": "PASSIVE",
        }
        args = command(server, model, projector, address, threads)
        proc = subprocess.Popen(
            args,
            cwd=work,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            ready(proc, address)
            yield address
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def result_row(response, key, target):
    result = response["choices"][0]
    content = result["message"]["content"]
    usage = response["usage"]
    if not isinstance(content, str):
        raise TypeError("The server did not return text.")
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    if cached:
        raise ValueError("Unexpected prompt reuse. This check requires a fresh context.")
    row = {
        "case": key,
        "answer": content,
        "finish": result["finish_reason"],
        "input_tokens": usage["prompt_tokens"],
        "output_tokens": usage["completion_tokens"],
        "cached_tokens": cached,
    }
    if target is not None:
        row.update(expected=target, match=content.strip().casefold() == target)
    return row


def answer(address, key, prompt, image, target, limit):
    body = payload(prompt, image, limit)
    return result_row(request(address, "/v1/chat/completions", body), key, target)


def report_header(threads):
    return {
        "schema": "neutrino-image-v1",
        "credit": CREDIT,
        "verified": True,
        "threads": threads,
        "model_sha256": PINS[MODEL][1],
        "projector_sha256": PINS[PROJECTOR][1],
        "bundle_manifest_sha256": PINS["SHA256SUMS"][1],
        "cases_sha256": CASES_SHA256,
        "results": [],
    }


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__, epilog=CREDIT, allow_abbrev=False)
    parser.add_argument("image", nargs="?", type=Path, help="Local PNG or JPEG up to 8 MiB")
    parser.add_argument(
        "question", nargs="?", help="Question about this image, up to 1,000 UTF-8 bytes"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--example", type=int, metavar="N", help="Run one of the 16 included examples"
    )
    group.add_argument(
        "--suite", action="store_true", help="Run all examples plus four text-only controls"
    )
    group.add_argument(
        "--check", action="store_true", help="Check all files without starting the server"
    )
    parser.add_argument(
        "--bundle", type=Path, default=Path("."), help="Extracted Linux CPU package (default here)"
    )
    parser.add_argument(
        "--model", type=Path, default=os.getenv("MODEL"), help="Path to the Trellis GGUF"
    )
    parser.add_argument("--projector", type=Path, help="Path to the Inkling Q8_0 projector")
    parser.add_argument("--threads", type=int, default=2, help="CPU threads, 1–128 (default 2)")
    parser.add_argument("--max-tokens", type=int, help="Custom image only, 1–512 (default 128)")
    parser.add_argument(
        "--json", action="store_true", help="Print one JSON object with answers and token counts"
    )
    args = parser.parse_args(argv)
    if not 1 <= args.threads <= 128:
        parser.error("Use 1 to 128 CPU threads.")
    if args.example is not None and not 1 <= args.example <= 16:
        parser.error("Choose an example from 1 to 16.")
    if args.check or args.suite or args.example is not None:
        if args.image is not None or args.max_tokens is not None:
            parser.error(
                "Use a custom image and a question, or one of --example, --suite or --check."
            )
        args.max_tokens = 12
    else:
        if not (args.image and args.question and args.question.strip()):
            parser.error("Supply a local file and a quoted question, or try --example 1.")
        if len(args.question.encode("utf-8")) > 1000:
            parser.error("Keep the question under 1,001 UTF-8 bytes.")
        if args.max_tokens is None:
            args.max_tokens = 128
        if not 1 <= args.max_tokens <= 512:
            parser.error("Use 1 to 512 output tokens.")
    return args


def jobs(args):
    if args.check:
        return []
    if args.image:
        return [("local", args.question, read_image(args.image), None)]
    items = list(cases())
    return items if args.suite else [items[args.example - 1]]


def display(row, suite):
    # Keep terminal control sequences out of human-readable output.
    text = "".join(c if c.isprintable() or c in "\n\t" else "?" for c in row["answer"])
    if suite:
        print(f"{row['case']}\t{json.dumps(text, ensure_ascii=False)}", flush=True)
    else:
        print(text)
    if row["finish"] == "length":
        print("Reached the reply limit.", file=sys.stderr)


def run(args):
    check_cpu()
    tasks = jobs(args)
    root = args.bundle.resolve(strict=True)
    print("Checking the CPU package and both GGUF files…", file=sys.stderr)
    server = check_bundle(root)
    projector = verified(args.projector or root / PROJECTOR, PROJECTOR)
    model = verified(args.model or root / MODEL, MODEL)
    report = report_header(args.threads)
    if args.check:
        print(json.dumps(report) if args.json else "All checksums matched.")
        return
    print("Starting the local CPU server. This can take several minutes.", file=sys.stderr)
    with serve(server, model, projector, args.threads) as address:
        for i, task in enumerate(tasks, start=1):
            if args.suite:
                print(f"Running {i} of {len(tasks)}", file=sys.stderr)
            row = answer(address, *task, args.max_tokens)
            report["results"].append(row)
            if not args.json:
                display(row, args.suite)
    if args.suite:
        images = [row for row in report["results"] if "match" in row]
        report["correct"] = sum(row["match"] for row in images)
        report["image_count"] = len(images)
        if not args.json:
            print(
                f"{report['correct']}/{len(images)} images matched. Four text-only replies shown separately."
            )
    if args.json:
        print(json.dumps(report, allow_nan=False))


def stop(signum, frame):
    raise KeyboardInterrupt


def main():
    args = arguments(sys.argv[1:])
    print(CREDIT, file=sys.stderr)
    signal.signal(signal.SIGTERM, stop)
    try:
        run(args)
    except KeyboardInterrupt:
        return 130
    except (
        OSError,
        RuntimeError,
        ValueError,
        http.client.HTTPException,
        zipfile.BadZipFile,
        KeyError,
        TypeError,
        IndexError,
        AttributeError,
    ) as exc:
        print(f"neutrino-image: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
