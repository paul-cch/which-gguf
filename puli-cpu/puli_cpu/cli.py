"""Run Loyal Puli 30B on a local Linux CPU."""

from __future__ import annotations

import argparse
import math
import os
import resource
import sys
import time
from pathlib import Path

from . import CREDIT, MAPPED_CREDIT
from .files import LICENSE, check_files, check_host, default_folder, download

FINAL = " to=user<|message|>"


def validate_prompt(text):
    if not text or not text.strip():
        raise ValueError("Provide a nonempty prompt.")
    if len(text) >= 100_000:
        raise ValueError("Use a prompt under 100,000 characters.")
    if "<|" in text:
        raise ValueError("This runner accepts plain text, without chat control tokens.")


class Prompts:
    def __init__(self, directory, think):
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        from tokenizers import Tokenizer

        source = (directory / "chat_template.jinja").read_text()
        self.template = ImmutableSandboxedEnvironment(autoescape=False).from_string(
            source
        )
        self.tok = Tokenizer.from_file(str(directory / "tokenizer.json")).compile()
        self.think = think

    def render(self, text):
        validate_prompt(text)
        rendered = self.template.render(
            messages=[{"role": "user", "content": text}],
            bos_token="<|begin_of_text|>",
            add_generation_prompt=True,
            reasoning_strength=self.think or "low",
            tools=None,
        )
        if not rendered.endswith("<|start|>assistant"):
            raise ValueError("Unexpected chat template")
        # Start directly in the user-facing channel unless asked to reason.
        return rendered if self.think else rendered + FINAL

    def encode(self, text, limit):
        ids = self.tok.encode(self.render(text), add_special_tokens=False).ids
        if not ids or ids[0] != 200000 or ids.count(200000) != 1:
            raise ValueError("Unexpected beginning of sequence")
        if len(ids) + limit > 8192:
            raise ValueError(
                "The CPU demo supports up to 8,192 prompt and response tokens combined."
            )
        return ids

    def prefix(self):
        # Use the verified template only. Never cache user input between requests.
        boundary = "<|start|>user<|message|>"
        prefix, mark, _ = self.render("Example").partition(boundary)
        if not mark:
            raise ValueError("Missing user turn")
        return self.tok.encode(prefix + mark, add_special_tokens=False).ids


def visible(text, think):
    if think:
        _, mark, text = text.partition(FINAL)
        if not mark:
            return ""
    return "".join(
        char
        for char in text.split("<|", 1)[0]
        if char in "\n\t" or ord(char) >= 32 and not 127 <= ord(char) <= 159
    )


def chat(model, tok, ids, args, prefix=None):
    from .model import STOP, generate

    if not args.quiet:
        print(f"Processing {len(ids)} prompt tokens…", file=sys.stderr, flush=True)
    start = time.monotonic()
    out, shown, first = [], "", None
    for new in generate(
        model, ids, args.max_tokens, args.temperature, args.seed, prefix
    ):
        if first is None:
            first = time.monotonic()
        out.append(new)
        if new in STOP:
            break
        answer = visible(tok.decode(out, skip_special_tokens=False), args.think)
        if answer.endswith("\ufffd") or not answer.startswith(shown):
            continue
        print(answer[len(shown) :], end="", flush=True)
        shown = answer
    print(flush=True)
    if not args.quiet:
        elapsed = time.monotonic()
        rate = (len(out) - 1) / max(1e-6, elapsed - first)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        print(
            f"{len(out)} tokens generated. First token in {first - start:.2f} s after load. "
            f"Then {rate:.2f} tokens/s. Peak RSS {peak:.2f} GiB.",
            file=sys.stderr,
        )
    if not shown.strip():
        raise ValueError(
            "No visible answer within the limit. Increase --max-tokens or omit --think."
        )


def interactive(model, prompts, args):
    from .model import Prefix

    if not args.quiet:
        print(
            "Preparing the shared template. Each line starts a new conversation. "
            "Enter /quit or press Ctrl-D to stop.",
            file=sys.stderr,
            flush=True,
        )
    prefix = Prefix(model, prompts.prefix())
    while True:
        if sys.stdin.isatty():
            print("> ", end="", file=sys.stderr, flush=True)
        line = sys.stdin.readline(100_001)
        if not line or line.strip() == "/quit":
            return
        if len(line) > 100_000:
            raise ValueError("Use one prompt per line, under 100,000 characters.")
        if not line.strip():
            continue
        try:
            ids = prompts.encode(line.rstrip("\n"), args.max_tokens)
            chat(model, prompts.tok, ids, args, prefix)
        except ValueError as err:
            print(f"puli-cpu: {err}", file=sys.stderr)


def parser():
    cli = argparse.ArgumentParser(
        description=__doc__, epilog=f"Read the model terms before use. {LICENSE}"
    )
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "prompt", nargs="?", help="One text prompt. Use - for standard input."
    )
    cli.add_argument(
        "--model-dir",
        type=Path,
        help="Local checkpoint directory. Defaults to a separate cache for each format.",
    )
    cli.add_argument(
        "--mapped",
        action="store_true",
        help="Use the CPU-ready 8.51 GB memory-mapped version. Default is Loyal's original 7.00 GB checkpoint.",
    )
    cli.add_argument(
        "--download",
        action="store_true",
        help="Fetch the selected version from the Hub",
    )
    mode.add_argument(
        "--interactive",
        "-i",
        action="store_true",
        help="Keep weights loaded. Each line is a separate prompt.",
    )
    mode.add_argument(
        "--check", action="store_true", help="Verify model files and CPU, then exit"
    )
    cli.add_argument(
        "--threads",
        type=int,
        default=min(4, len(os.sched_getaffinity(0))),
        help="OpenMP threads, default up to four",
    )
    cli.add_argument(
        "--max-tokens",
        type=int,
        default=128,
        help="Maximum output, including any thinking tokens",
    )
    cli.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Greedy by default. Try 1.0 for sampling.",
    )
    cli.add_argument("--seed", type=int, help="Random seed for sampling")
    cli.add_argument(
        "--think",
        choices=("low", "medium", "high", "xhigh"),
        help="Let the model reason before answering. Only the final answer is displayed.",
    )
    cli.add_argument(
        "--precise",
        action="store_true",
        help="Use an extra pass to reduce activation rounding error",
    )
    cli.add_argument("--quiet", action="store_true", help="Hide progress and timings")
    return cli


def main():
    cli = parser()
    args = cli.parse_args()
    print(MAPPED_CREDIT if args.mapped else CREDIT, file=sys.stderr, flush=True)
    if args.model_dir is None:
        args.model_dir = default_folder(args.mapped)
    if not 1 <= args.max_tokens <= 8192 or not 1 <= args.threads <= 128:
        cli.error("Choose 1 to 8192 output tokens and 1 to 128 CPU threads.")
    if not math.isfinite(args.temperature) or not 0 <= args.temperature <= 10:
        cli.error("Temperature must be between 0 and 10.")
    if args.seed is not None and args.seed < 0:
        cli.error("Use a nonnegative seed.")
    try:
        check_host()
        if args.prompt is not None:
            prompt = sys.stdin.read(100_000) if args.prompt == "-" else args.prompt
            validate_prompt(prompt)
        os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
        from .model import Model

        if args.download:
            print(f"Model terms apply. {LICENSE}", file=sys.stderr, flush=True)
            download(args.model_dir, mapped=args.mapped)
        if not args.quiet:
            print("Verifying file checksums…", file=sys.stderr, flush=True)
        check_files(args.model_dir, mapped=args.mapped)
        prompts = Prompts(args.model_dir, args.think)
        if args.check:
            ids = prompts.encode("Test", 1)
            print(
                f"CPU, native extension and checkpoint verified. Test prompt has {len(ids)} tokens."
            )
            return 0
        if not args.interactive:
            ids = prompts.encode(prompt, args.max_tokens)
        start = time.monotonic()

        def progress(i):
            if not args.quiet and (i % 10 == 0 or i == 52):
                print(f"Packed {i}/52 layers.", file=sys.stderr, flush=True)

        model = Model(
            args.model_dir, args.threads, args.precise, progress, mapped=args.mapped
        )
        if not args.quiet:
            print(
                f"Loaded in {time.monotonic() - start:.1f} s.",
                file=sys.stderr,
                flush=True,
            )
        if args.interactive:
            interactive(model, prompts, args)
        else:
            chat(model, prompts.tok, ids, args)
    except (OSError, ValueError, RuntimeError, ImportError) as err:
        print(f"puli-cpu: {err}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
