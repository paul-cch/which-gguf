"""Generate expected Mistral 5 Nano token IDs with the pinned Mistral tokenizer."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from copy import deepcopy
from pathlib import Path

from cases import cases

VERSION = "1.13.1"
TEKKEN = "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c"


def generate(tokenizer_path):
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    if importlib.metadata.version("mistral-common") != VERSION:
        raise ValueError(f"Use mistral-common=={VERSION}")
    with tokenizer_path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != TEKKEN:
            raise ValueError("Wrong tekken.json")
    tokenizer = MistralTokenizer.from_file(str(tokenizer_path))
    rows = []
    for case in cases():
        body = case["body"]
        request = ChatCompletionRequest.from_openai(**deepcopy(body))
        result = tokenizer.encode_chat_completion(request)
        if not result.tokens or result.tokens[0] != 1 or not result.text:
            raise ValueError("Expected text and a beginning-of-sequence token")
        rows.append({**case, "tokens": result.tokens, "text": result.text})
    unique = {(row["history"], row["effort"]) for row in rows}
    expected = [row["tokens"] for row in rows if row["effort"] == "high"]
    auto = [row["tokens"] for row in rows if row["effort"] == "default"]
    if (
        len(rows) != 160
        or len(unique) != 160
        or len(expected) != 40
        or auto != expected
    ):
        raise ValueError("Unexpected count or default reasoning level")
    return {"mistral_common": VERSION, "tekken_sha256": TEKKEN, "cases": rows}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tokenizer", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    data = generate(args.tokenizer)
    with args.output.open("x") as stream:
        json.dump(data, stream, separators=(",", ":"), ensure_ascii=False)
        stream.write("\n")
