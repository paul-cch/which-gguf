"""Small, fixed, short-answer check for the CPU runner and the GGUF conversion."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import resource
import subprocess
import time
from pathlib import Path

from puli_cpu import CREDIT, MAPPED_CREDIT
from puli_cpu.cli import Prompts, visible
from puli_cpu.files import check_files, check_host

CASES = (
    ("addition", "What is 17 + 25? Reply with just the number.", "42"),
    ("copy", "Return only the code between the brackets. [K7Q9]", "K7Q9"),
    ("capital", "What is the capital of Japan? One word.", "Tokyo"),
    ("spanish", "Escribe el número 7 con letras en español. Solo la palabra.", "siete"),
    (
        "quantity",
        "Each box holds 3 apples. How many apples are in 4 full boxes? Reply with the number.",
        "12",
    ),
    ("field", 'Return just the id from {"year": 2025, "id": 391, "count": 8}.', "391"),
    ("color", "What color is #0000FF in English? Reply with one word.", "blue"),
    (
        "sort",
        "Sort these numbers from smallest to largest. Use commas only. 8,2,5",
        "2,5,8",
    ),
)
LIMIT = 16
BASED = "Based on Loyal Puli 30B by Loyal (https://loyal.ai). Converted to mixed Q4_K_M GGUF by Which GGUF?"
SETTINGS = [
    "--offline",
    "--no-conversation",
    "--no-display-prompt",
    "--no-escape",
    "--color",
    "off",
    "--no-repack",
    "--fit",
    "off",
    "-ngl",
    "0",
    "-c",
    "2048",
    "-fa",
    "on",
    "-t",
    "4",
    "-tb",
    "4",
    "-b",
    "512",
    "-ub",
    "128",
    "-n",
    str(LIMIT),
    "--temp",
    "0",
    "--seed",
    "44",
    "--no-warmup",
]


def sha(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def normalized(s):
    return re.sub(r"\s*,\s*", ",", s.strip().casefold().removesuffix(".")).strip()


def completion_text(stdout):
    # b13638 tools/completion/completion.cpp prints this after an EOG token.
    # Remove one terminal CLI marker. Leave any literal occurrences intact.
    marker = " [end of text]\n"
    text = stdout.rstrip("\n") + "\n"
    return text.removesuffix(marker), text.endswith(marker)


def prompts(formatter):
    for case, question, target in CASES:
        ids = formatter.encode(question, LIMIT)
        yield case, question, target, ids


def check_tokens(tool, model, template, question, ids):
    # llama-completion supplies the beginning of sequence automatically.
    raw = template.render(question).removeprefix("<|begin_of_text|>")
    cmd = [tool, "-m", model, "--offline", "--ids", "--stdin"]
    p = subprocess.run(
        cmd, input=raw.encode(), capture_output=True, check=True, timeout=120
    )
    if json.loads(p.stdout) != ids:
        raise ValueError("The two tokenizers disagreed.")
    return raw


def summarize(case, ids, output, target, elapsed):
    return {
        "case": case,
        "prompt_tokens": len(ids),
        "prompt_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        "matches": normalized(output) == normalized(target),
        "nonempty": bool(output.strip()),
        "seconds": round(elapsed, 3),
    }


def native(args, template, stats):
    from puli_cpu.model import STOP, Model, Prefix, generate

    start = time.monotonic()
    model = Model(
        args.files, 4, args.engine == "precise", mapped=args.engine != "original"
    )
    stats["open_seconds"] = round(time.monotonic() - start, 3)
    start = time.monotonic()
    prefix = Prefix(model, template.prefix())
    stats["prefix_tokens"] = len(prefix.ids)
    stats["prefix_seconds"] = round(time.monotonic() - start, 3)
    all_tokens = []
    for case, _, target, ids in prompts(template):
        start = time.monotonic()
        answer = []
        for token in generate(model, ids, LIMIT, 0.0, 44, prefix):
            if not answer:
                first = time.monotonic() - start
            answer.append(token)
        elapsed = time.monotonic() - start
        output = visible(template.tok.decode(answer, skip_special_tokens=False), False)
        record = summarize(case, ids, output, target, elapsed)
        record.update(
            first_seconds=round(first, 3), tokens=len(answer), ended=answer[-1] in STOP
        )
        all_tokens.append(answer)
        yield record
    stats["output_token_sha256"] = hashlib.sha256(
        json.dumps(all_tokens).encode()
    ).hexdigest()
    stats["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def gguf(args, template, stats):
    if args.engine != "tokens":
        stats["model_sha256"] = sha(args.gguf)
    stats["program_sha256"] = sha(args.bin / "llama-completion")
    stats["flags"] = SETTINGS
    for case, question, target, ids in prompts(template):
        raw = check_tokens(
            args.bin / "llama-tokenize", args.gguf, template, question, ids
        )
        if args.engine == "tokens":
            yield {"case": case, "prompt_tokens": len(ids)}
            continue
        cmd = [args.bin / "llama-completion", "-m", args.gguf, *SETTINGS, "-p", raw]
        start = time.monotonic()
        p = subprocess.run(
            cmd, capture_output=True, stdin=subprocess.DEVNULL, timeout=900, check=False
        )
        elapsed = time.monotonic() - start
        if p.returncode:
            raise RuntimeError(
                f"llama-completion failed on {case} with exit code {p.returncode}"
            )
        text, ended = completion_text(p.stdout.decode("utf-8", errors="replace"))
        timings = p.stderr.decode("utf-8", errors="replace")
        pp = re.search(
            r"prompt eval time\s*=\s*([0-9.]+) ms\s*/\s*(\d+) tokens", timings
        )
        dec = re.search(r"\s{2}eval time\s*=\s*([0-9.]+) ms\s*/\s*(\d+) runs", timings)
        if not pp or int(pp.group(2)) != len(ids):
            raise ValueError(f"Unexpected prefill length for {case}")
        record = summarize(case, ids, text, target, elapsed)
        record.update(prefill_seconds=float(pp.group(1)) / 1000, ended=ended)
        if dec:
            record.update(
                decode_seconds=float(dec.group(1)) / 1000,
                decode_steps=int(dec.group(2)),
            )
        yield record
    stats["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--files",
        required=True,
        type=Path,
        help="Local original or CPU-ready checkpoint",
    )
    cli.add_argument(
        "--engine",
        required=True,
        choices=["original", "mapped", "precise", "gguf", "tokens"],
    )
    cli.add_argument("--release", choices=("1.0", "1.5"), default="1.0")
    cli.add_argument("--gguf", type=Path)
    cli.add_argument("--bin", type=Path, help="Directory containing b13638 tools")
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    if args.out.exists():
        cli.error("Use a new report path.")
    use_gguf = args.engine in ("gguf", "tokens")
    credit = (
        BASED if use_gguf else (CREDIT if args.engine == "original" else MAPPED_CREDIT)
    )
    if args.release == "1.5":
        if args.engine in ("mapped", "precise"):
            cli.error("Mapped files are available for Puli 1.0 only.")
        credit = credit.replace("Loyal Puli 30B", "Loyal Puli 1.5")
    print(credit, flush=True)
    if use_gguf and not (args.bin and args.gguf):
        cli.error("The GGUF route needs --bin and --gguf.")
    os.umask(0o077)
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    if args.engine != "tokens":
        check_host()
        check_files(
            args.files,
            mapped=args.engine in ("mapped", "precise"),
            release=args.release,
        )
    template = Prompts(args.files, None, args.release, current_date="2026-12-24")
    report = {
        "credit": credit,
        "engine": args.engine,
        "release": args.release,
        "cases": [],
        "program": sha(Path(__file__)),
    }
    for row in (gguf if use_gguf else native)(args, template, report):
        print(
            row["case"],
            row["prompt_tokens"],
            row.get("matches", "identical tokens"),
            flush=True,
        )
        report["cases"].append(row)
    if len(report["cases"]) != len(CASES):
        raise ValueError("Incomplete run")
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
