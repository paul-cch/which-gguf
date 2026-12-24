"""Run eight Puli 1.5 short prompts together through the b13638 C API.

The compiled program reads the memory-mapped GGUF and keeps a separate generation
for each prompt. The input and outputs are local. Only the test summary is saved.
"""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

from probe import CASES, LIMIT, Prompts, check_tokens, normalized, prompts, sha

CREDIT = "Based on Loyal Puli 1.5 by Loyal (https://loyal.ai). Converted to mixed Q4_K_M GGUF by Which GGUF?"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--files",
        required=True,
        type=Path,
        help="Puli 1.5 reference tokenizer and template",
    )
    parser.add_argument("--gguf", required=True, type=Path)
    parser.add_argument("--batch", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new report path.")
    os.umask(0o077)
    print(CREDIT, flush=True)
    from puli_cpu.files import NAL, PULI_15, verify

    verify(args.files / "LICENSE-NAL.txt", NAL)
    verify(args.files / "SHA256SUMS", PULI_15.manifest)
    hashes = {
        file: digest
        for digest, file in (
            line.split("  ")
            for line in (args.files / "SHA256SUMS").read_text().splitlines()
        )
    }
    for name in ("chat_template.jinja", "tokenizer.json"):
        verify(args.files / name, hashes[name])
    model_hash = sha(args.gguf)
    print("GGUF SHA-256", model_hash, flush=True)
    formatter = Prompts(args.files, None, "1.5", current_date="2026-12-24")
    rows = list(prompts(formatter))
    for _, question, _, ids in rows:
        check_tokens(args.tokenizer, args.gguf, formatter, question, ids)
    data = "".join(" ".join(map(str, ids)) + "\n" for _, _, _, ids in rows)
    run = subprocess.run(
        [args.batch, args.gguf],
        input=data,
        text=True,
        stdout=subprocess.PIPE,
        check=True,
        timeout=10800,
    )
    answers = [[] for _ in rows]
    ended = [False] * len(rows)
    for line in run.stdout.splitlines():
        case, step, token, stop = map(int, line.split())
        if not (
            0 <= case < len(CASES)
            and step == len(answers[case]) < LIMIT
            and 0 <= token < 202048
            and stop in (0, 1)
            and not ended[case]
        ):
            raise ValueError("Invalid answer record")
        answers[case].append(token)
        ended[case] = bool(stop)
    observations = []
    for (name, _, target, ids), output, stop in zip(rows, answers, ended, strict=True):
        if not output or (not stop and len(output) != LIMIT):
            raise ValueError("Incomplete answer")
        text = formatter.tok.decode(
            output[:-1] if stop else output, skip_special_tokens=False
        )
        observations.append(
            {
                "case": name,
                "prompt_tokens": len(ids),
                "prompt_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                "answer_tokens_with_stop": len(output),
                "ended": stop,
                "matches": normalized(text) == normalized(target),
                "nonempty": bool(text.strip()),
            }
        )
    result = {
        "credit": CREDIT,
        "model_sha256": model_hash,
        "llama_cpp": "b13638",
        "backend_sha256": sha(Path(os.environ["GGML_BACKEND_PATH"])),
        "program_sha256": sha(args.batch),
        "checks_sha256": sha(Path(__file__)),
        "engine": "CPU batch, shared prefix, direct answers",
        "sequences": len(rows),
        "context_total": 2048,
        "batch": 512,
        "microbatch": 512,
        "threads": 2,
        "max_new_tokens": LIMIT,
        "greedy": True,
        "cache": "f16",
        "repack": False,
        "template_date": "2026-12-24",
        "reasoning_effort": "low",
        "output_token_sha256": hashlib.sha256(json.dumps(answers).encode()).hexdigest(),
        "cases": observations,
    }
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    print(
        "Matches",
        sum(item["matches"] for item in observations),
        "of",
        len(rows),
        "Ended",
        sum(ended),
    )


if __name__ == "__main__":
    main()
