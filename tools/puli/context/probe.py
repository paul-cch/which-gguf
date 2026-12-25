"""Build, grade or run a fixed Puli 1.5 retrieval check on your own machine."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

if __package__:
    from . import long_prompt as lp
else:
    if "__loader__" in globals() and hasattr(__loader__, "archive"):
        import long_prompt as lp
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import long_prompt as lp

FIRST = "a3a0fa4d2e87904e685058327d790f532a07efcf"
CHECKSUMS = {
    lp.MANIFEST: lp.REVISION,
    "ec050a1f22de9172e88a7d4a5b371649c4f59756fc738d239db758046d39b0cf": FIRST,
}
SIZES = (512, 2048, 130560, 500000, 1000000, 1048064)
PRELUDE = """import runpy,sys
from pathlib import Path
src = Path(sys.argv.pop(1)).resolve()
sys.path.insert(0, str(src))
runpy.run_path(str(src/"chat.py"), run_name="__main__")
"""


def example(n):
    if hasattr(__loader__, "archive"):
        raw = __loader__.get_data("prompts.json")
    else:
        raw = Path(__file__).with_name("prompts.json").read_bytes()
    item = json.loads(raw)[str(n)]
    text, answers, rows = lp.register(item["records"], item["pad"], item["seed"])
    lp.require(
        item["prompt_tokens"] == n
        and answers == item["expected"]
        and rows == item["target_rows"]
        and lp.sha(text.encode()) == item["prompt_sha256"],
        "This interpreter generated a different prompt. Try Python 3.12.",
    )
    return text, item


def isolated_copy(source, folder):
    """Reuse weights. Keep unrelated importable files out of the run directory."""
    source = source.resolve(strict=True)
    license_text = lp.read(source / "LICENSE-NAL.txt", lp.LICENSE)
    with (source / "SHA256SUMS").open("rb") as f:
        manifest = f.read(65537)
    digest = hashlib.sha256(manifest).hexdigest()
    lp.require(digest in CHECKSUMS, "Use a complete, supported Puli 1.5 download.")
    (folder / "LICENSE-NAL.txt").write_bytes(license_text)
    (folder / "SHA256SUMS").write_bytes(manifest)
    for line in manifest.decode().splitlines():
        h, name = line.split("  ")
        p = source / name
        # Loyal's unpack.check() verifies every entry again before inference.
        if name.endswith(".st"):
            lp.require(
                p.is_file(), f"Missing {name}. Use a complete Puli 1.5 checkpoint."
            )
            (folder / name).symlink_to(p)
        else:
            (folder / name).write_bytes(lp.read(p, h))
    return CHECKSUMS[digest]


def report(stdout, stderr, item):
    match = re.findall(
        r"^Input tokens (\d+) Finished by (budget|stop)$", stderr, re.MULTILINE
    )
    end = re.findall(
        r"^Tokens (\d+) Peak PyTorch GPU allocation in GB (\d+(?:\.\d+)?)$",
        stderr,
        re.MULTILINE,
    )
    lp.require(
        len(match) == len(end) == 1, "Missing or duplicate chat.py completion record."
    )
    (n, reason), (count, peak) = match[0], end[0]
    lp.require(
        int(n) == item["prompt_tokens"]
        and 0 <= int(count) <= lp.REPLY
        and (reason == "budget") == (int(count) == lp.REPLY)
        and float(peak) > 0,
        "Check input or output length and GPU allocation.",
    )
    result = lp.grade(stdout, item["expected"])
    return dict(
        prompt_tokens=int(n),
        prompt_sha256=item["prompt_sha256"],
        generated_tokens=int(count),
        finish=reason,
        final_answer=stdout.strip()
        not in ("", "[No final answer within the token limit]"),
        peak_pytorch_gb=float(peak),
        reply_cap=lp.REPLY,
        prefill=2048,
        effort="low",
        **result,
    )


def run(folder, text, item):
    lp.require(
        sys.platform == "linux" and sys.version_info >= (3, 11),
        "Use Linux and Python 3.11+ for the CUDA test.",
    )
    with tempfile.TemporaryDirectory(prefix="puli-test-") as work:
        root = Path(work)
        pinned = isolated_copy(folder, root)
        prompt = root / "prompt.txt"
        prompt.write_bytes(text.encode())
        print(
            f"Running {item['prompt_tokens']:,} input tokens with Loyal’s chat.py at {pinned}.",
            file=sys.stderr,
            flush=True,
        )
        env = dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
        )
        start = time.monotonic()
        result = subprocess.run(
            [
                sys.executable,
                "-IB",
                "-c",
                PRELUDE,
                root,
                "--file",
                prompt,
                "--prefill",
                "2048",
                "--max-tokens",
                str(lp.REPLY),
                "--strength",
                "low",
            ],
            cwd=root,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=False,
            encoding="utf-8",
            errors="replace",
        )
        if result.returncode:
            lines = result.stderr.strip().splitlines()
            hint = ascii(lines[-1][:240]) if lines else "no diagnostic"
            raise ValueError(
                f"chat.py exited with {result.returncode} ({hint}). No result."
            )
        return dict(
            revision=pinned,
            elapsed_seconds=round(time.monotonic() - start, 2),
            **report(result.stdout, result.stderr, item),
        )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, prog="puli-context", allow_abbrev=False
    )
    parser.add_argument("tokens", type=int, choices=SIZES)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument(
        "--save",
        type=Path,
        metavar="FILE",
        help="Save only the synthetic prompt to a new file.",
    )
    choice.add_argument(
        "--score",
        type=Path,
        metavar="FILE",
        help="Grade a plain final answer from a file.",
    )
    choice.add_argument(
        "--cuda",
        type=Path,
        metavar="FOLDER",
        help="Run Loyal's pinned chat.py using a local Puli 1.5 checkpoint on NVIDIA.",
    )
    args = parser.parse_args()
    print(lp.CREDIT, file=sys.stderr, flush=True)
    text, item = example(args.tokens)
    if args.save:
        with args.save.open("xb") as f:
            f.write(text.encode())
        print(
            f"Saved {item['records']:,} records. Puli 1.5 input with the low-effort template: {args.tokens:,} tokens. No inference run.",
            file=sys.stderr,
        )
        return
    if args.score:
        with args.score.open("rb") as f:
            raw = f.read(65537)
        lp.require(len(raw) <= 65536, "Use only the final answer, up to 64 KiB.")
        data = lp.grade(raw.decode(), item["expected"])
    else:
        data = run(args.cuda, text, item)
    print(json.dumps(data, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    os.umask(0o077)
    try:
        main()
    except (OSError, ValueError) as exc:
        raise SystemExit(f"puli-context: {exc}") from None
