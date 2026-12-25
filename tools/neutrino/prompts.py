"""Reference prompts for Neutrino-2 by Fermion Research. No weights needed."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

CREDIT = "Powered by Neutrino, Fermion Research"
EXAMPLES = [
    ("add", [("user", "What is 17 + 25? Reply with just the number.")], "42"),
    ("city", [("user", "What is the capital of Japan? Reply with one word.")], "Tokyo"),
    ("copy", [("user", "Copy this code exactly and say nothing else: K7Q9")], "K7Q9"),
    (
        "field",
        [
            (
                "user",
                'Read this JSON: {"bird":"tern","tree":"pine"}. Reply with only the value of bird.',
            )
        ],
        "tern",
    ),
    (
        "history",
        [
            ("user", "What is the capital of Italy? Reply with one word."),
            ("assistant", "Rome"),
            ("user", "And France?"),
        ],
        "Paris",
    ),
    (
        "spanish",
        [("user", "¿Cuántos lados tiene un triángulo? Responde solo con el número.")],
        "3",
    ),
    (
        "order",
        [
            ("system", "Answer with a single digit."),
            ("user", "Which is the smallest of 7, 3 and 9?"),
        ],
        "3",
    ),
    ("stream", [("user", "What is 17 + 25? Reply with just the number.")], "42"),
]


def messages(turns):
    return [{"role": role, "content": text} for role, text in turns]


def fingerprint(text, ids):
    return {
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "tokens": len(ids),
        "ids_sha256": hashlib.sha256(
            json.dumps(ids, separators=(",", ":")).encode()
        ).hexdigest(),
    }


def reference(original):
    import tokenizers
    import transformers
    from transformers.utils.chat_template_utils import render_jinja_template

    pins = json.loads(Path(__file__).with_name("pinned.json").read_bytes())
    for name in ("tokenizer.json", "chat_template.jinja"):
        if (
            hashlib.sha256((original / name).read_bytes()).hexdigest()
            != pins["files"][name]
        ):
            raise ValueError(f"Check {name}")
    table = tokenizers.Tokenizer.from_file(str(original / "tokenizer.json"))
    template = (original / "chat_template.jinja").read_text(encoding="utf-8")
    rendered, _ = render_jinja_template(
        conversations=[messages(turns) for _, turns, _ in EXAMPLES],
        chat_template=template,
        enable_thinking=False,
        add_generation_prompt=True,
    )
    records = {}
    for text, (name, _, _) in zip(rendered, EXAMPLES, strict=True):
        ids = table.encode(text, add_special_tokens=False).ids
        if not text.endswith("<|message_model|><|content_text|>") or ids[-2:] != [
            200001,
            200004,
        ]:
            raise ValueError("Unexpected generation prompt")
        records[name] = fingerprint(text, ids)
    return {
        "credit": CREDIT,
        "revision": pins["revision"],
        "transformers": transformers.__version__,
        "tokenizers": tokenizers.__version__,
        "enable_thinking": False,
        "cases": records,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("original", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    result = reference(args.original)
    print(CREDIT)
    print({name: test["tokens"] for name, test in result["cases"].items()})
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
