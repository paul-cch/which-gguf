"""Generate the private test runner's input from the Neutrino-2 template.

Run from a checkout alongside the pinned tokenizer. No model weights or network.
Powered by Neutrino, Fermion Research.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


def generate(original, mode):
    import tokenizers
    from prompts import EXAMPLES, fingerprint, messages
    from transformers.utils.chat_template_utils import render_jinja_template

    pin = json.loads((HERE.parent / "pinned.json").read_bytes())
    for name in ("chat_template.jinja", "tokenizer.json"):
        if (
            hashlib.sha256((original / name).read_bytes()).hexdigest()
            != pin["files"][name]
        ):
            raise ValueError(f"Check {name}")
    template = (original / "chat_template.jinja").read_text(encoding="utf-8")
    table = tokenizers.Tokenizer.from_file(str(original / "tokenizer.json"))
    refs = json.loads((HERE.parent / "references.json").read_bytes())["cases"]
    samples = [(k, turns, 12) for k, turns, _ in EXAMPLES if k != "stream"]
    prose = (
        "moon",
        [
            (
                "user",
                "In four short sentences, explain why the same side of the Moon always faces Earth.",
            )
        ],
        32,
    )
    if mode == "short":
        samples = samples[:1]
    elif mode == "time":
        samples = [*samples[:1], prose]
    elif mode == "full":
        samples = [*samples, prose]
    else:
        raise ValueError(mode)
    texts, _ = render_jinja_template(
        conversations=[messages(turns) for _, turns, _ in samples],
        chat_template=template,
        enable_thinking=False,
        add_generation_prompt=True,
    )
    lines = [str(len(samples))]
    for text, (name, _, cap) in zip(texts, samples, strict=True):
        ids = table.encode(text, add_special_tokens=False).ids
        if name != "moon" and fingerprint(text, ids) != refs[name]:
            raise ValueError(name)
        if ids[-2:] != [200001, 200004] or len(ids) > 512:
            raise ValueError("unexpected input")
        lines.append(" ".join(map(str, [len(ids), cap, *ids])))
    return ("\n".join(lines) + "\n").encode()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("original", type=Path)
    cli.add_argument("mode", choices=("short", "time", "full"))
    cli.add_argument("output", type=Path)
    a = cli.parse_args()
    data = generate(a.original, a.mode)
    with a.output.open("xb") as f:
        f.write(data)
    print("Powered by Neutrino, Fermion Research")
    print(hashlib.sha256(data).hexdigest(), a.output.name)
