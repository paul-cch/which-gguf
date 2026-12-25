"""Make exact-length, synthetic Puli 1.5 retrieval prompts without downloading weights."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import tempfile
from pathlib import Path

REPO = "LoyalAI/Loyal-Puli-1.5-30B"
REVISION = "0a1513241ed08e53fcc3e6695f7bb0b69249c4a4"
MANIFEST = "1ef41c97c49dff981e2f828f0613efd0f9374fecd324878cbc6bcc74d3e97898"
LICENSE = "a9ea0204df7b1a1c83b3bdef4019e388167688846f3dfa71f941ef53f0da8db3"
CREDIT = "Powered by Loyal Puli 1.5 by Loyal (https://loyal.ai)."
FILES = (
    "config.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "tokenizer.json",
)
MAX = 1_048_576
REPLY = 512
DATE = "2026-12-25"
MARKS = ("Cedar", "Orchid", "Sparrow")
BEGIN = (
    "Find the three named parcels in this register. Each parcel has a six-digit code.\n"
)
END = (
    "End of register.\n"
    "Give the codes for Cedar, Orchid and Sparrow in that order. "
    "Reply with only the three six-digit codes separated by spaces."
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path, digest):
    with path.open("rb") as stream:
        raw = stream.read(32 * 2**20 + 1)
    require(
        len(raw) <= 32 * 2**20 and sha(raw) == digest,
        f"Check {path.name} at {REVISION}",
    )
    return raw


def verify(folder):
    read(folder / "LICENSE-NAL.txt", LICENSE)
    raw = read(folder / "SHA256SUMS", MANIFEST)
    return {
        name: h for h, name in (line.split("  ") for line in raw.decode().splitlines())
    }


def tokenizer(folder):
    from transformers import AutoTokenizer

    hashes = verify(folder)
    with tempfile.TemporaryDirectory() as slim:
        for name in FILES:
            (Path(slim) / name).write_bytes(read(folder / name, hashes[name]))
        return AutoTokenizer.from_pretrained(
            slim, local_files_only=True, trust_remote_code=False
        )


def encode(tok, text):
    return tok.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=True,
        return_dict=False,
        add_generation_prompt=True,
        current_date=DATE,
        reasoning_effort="low",
    )


def register(n, pad, seed):
    """The shuffled parcel IDs and values occupy disjoint numeric ranges."""
    require(8 <= n <= MAX // 10 and 0 <= pad < 10, "Invalid register size")
    rng = random.Random(seed)
    targets = rng.sample(range(500000, 1000000), 3)
    labels = rng.sample(range(100000, 500000), n)
    codes = [k for k in rng.sample(range(500000, 1000000), n + 3) if k not in targets][
        :n
    ]
    # Keep targets constant across lengths at a given seed. No duplicate codes.
    places = [n // 20, n // 2, n - 1 - n // 20]
    for code, index in zip(targets, places, strict=True):
        codes[index] = code
    selected = dict(zip(places, MARKS, strict=True))
    lines = [
        f"Record {selected.get(i, label)} | code {code}.\n"
        for i, (label, code) in enumerate(zip(labels, codes, strict=True))
    ]
    text = BEGIN + "".join(lines) + "Marks" + " x" * pad + ".\n" + END
    return text, [str(codes[i]) for i in places], places


def build(tok, length, seed=25):
    require(512 <= length <= MAX, "Choose an input between 512 and 1,048,576 tokens.")
    sample, _, _ = register(100, 0, seed)
    fixed = len(encode(tok, sample)) - 1000
    count, pad = divmod(length - fixed, 10)
    text, answers, rows = register(count, pad, seed)
    ids = encode(tok, text)
    require(len(ids) == length, f"Expected {length} tokens, got {len(ids)}.")
    positions = []
    for mark, answer in zip(MARKS, answers, strict=True):
        target = tok.encode(
            f"Record {mark} | code {answer}.\n", add_special_tokens=False
        )
        idx = next(
            (
                i
                for i, v in enumerate(ids)
                if v == target[0] and ids[i : i + len(target)] == target
            ),
            None,
        )
        require(idx is not None, "Missing target tokens")
        positions.append(idx)
    require(
        len(set(answers)) == 3 and all(text.count(answer) == 1 for answer in answers),
        "Duplicate answers",
    )
    return (
        text,
        ids,
        {
            "prompt_tokens": len(ids),
            "prompt_sha256": sha(text.encode()),
            "records": count,
            "target_rows": rows,
            "record_token_offsets": positions,
            "expected": answers,
            "seed": seed,
        },
    )


def grade(text, expected):
    """Separate an exact response from finding the right numbers with extra words."""
    wanted = " ".join(expected)
    values = re.findall(r"(?<!\d)\d{6}(?!\d)", text)
    return {
        "exact": " ".join(text.split()) == wanted,
        "codes_in_order": values == expected,
        "found": [code in values for code in expected],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "folder", type=Path, help="Pinned model folder or its tokenizer files"
    )
    parser.add_argument(
        "--tokens",
        type=int,
        required=True,
        help="Total input length including the chat template",
    )
    parser.add_argument("--seed", type=int, default=25)
    parser.add_argument(
        "--out", type=Path, required=True, help="New folder for prompt.txt and key.json"
    )
    args = parser.parse_args()
    require(not args.out.exists(), "Use a new folder for the test.")
    require(512 <= args.tokens <= MAX - REPLY, "Leave 512 positions for the reply.")
    print(CREDIT)
    tok = tokenizer(args.folder)
    text, _, info = build(tok, args.tokens, args.seed)
    args.out.mkdir(mode=0o700)
    for name, body in (
        ("prompt.txt", text),
        ("key.json", json.dumps(info, indent=2) + "\n"),
    ):
        with (args.out / name).open("x", encoding="utf-8", newline="") as out:
            out.write(body)
    print(
        f"Prepared {info['records']:,} records in {info['prompt_tokens']:,} input tokens. No inference run."
    )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        raise SystemExit(f"long_prompt: {exc}") from None
