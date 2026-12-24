"""Build fixed Cascade 3 chat prompts with NVIDIA's corrected local tokenizer."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = json.loads((HERE / "sources.json").read_bytes())["nvidia"]


def message(role, text, **fields):
    return {"role": role, "content": text, **fields}


def histories():
    yield "hello", [message("user", "Hi")], {}
    yield (
        "system",
        [
            message("system", "You are a helpful assistant."),
            message("user", "Explain how to diagnose and fix a failing unit test."),
        ],
        {},
    )
    yield "empty-system", [message("system", ""), message("user", "2 + 2?")], {}
    yield "code", [message("user", "Explain this.\n\n```py\nprint(0.1 + 0.2)\n```")], {}
    yield "unicode", [message("user", "Résumé · 東京 · أهلاً · नमस्ते · 🌍")], {}
    yield "formatting", [message("user", "  First line.\n\n\tNext line.\n")], {}
    user = message("user", "What colour do blue and yellow paint make?")
    follow = message("user", "Say it in French.")
    plain = message("assistant", "Green.")
    separate = message("assistant", "Green.", reasoning_content="Consider pigments.")
    inline = message("assistant", "<think>Consider pigments.</think>Green.")
    yield "conversation", [user, plain, follow], {}
    yield "inline", [user, inline, follow], {}
    yield "separate", [user, separate, follow], {}
    yield "truncate", [user, separate, follow], {"truncate_history_thinking": True}
    tools = [
        {
            "type": "function",
            "function": {
                "name": "weekday",
                "description": "Get the day of the week for a date.",
                "parameters": {
                    "type": "object",
                    "properties": {"date": {"type": "string"}},
                    "required": ["date"],
                },
            },
        }
    ]
    request = message("user", "What day was 1 January 2000?")
    yield "tool-definition", [request], {"tools": tools}
    yield (
        "tool-result",
        [
            request,
            message(
                "assistant",
                "",
                tool_calls=[
                    {
                        "type": "function",
                        "id": "call_001",
                        "function": {
                            "name": "weekday",
                            "arguments": {"date": "2000-01-01"},
                        },
                    }
                ],
            ),
            message("tool", "Saturday", tool_call_id="call_001"),
        ],
        {"tools": tools},
    )


def cases():
    for label, messages, params in histories():
        for mode, thinking in (("auto", None), ("on", True), ("off", False)):
            body = {"messages": messages}
            params = params.copy()
            if "tools" in params:
                body["tools"] = params["tools"]
            options = {k: v for k, v in params.items() if k != "tools"}
            if thinking is not None:
                options["enable_thinking"] = thinking
            if options:
                body["chat_template_kwargs"] = options
            yield f"{label}/{mode}", body


def check_files(folder):
    for name, digest in SOURCE["files"].items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected reference file {name}")


def reference(folder):
    from transformers import AutoTokenizer

    check_files(folder)
    tokenizer = AutoTokenizer.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False
    )
    results = []
    for name, body in cases():
        kwargs = dict(
            add_generation_prompt=True, **body.get("chat_template_kwargs", {})
        )
        if "tools" in body:
            kwargs["tools"] = body["tools"]
        prompt = tokenizer.apply_chat_template(
            body["messages"], tokenize=False, **kwargs
        )
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        direct = tokenizer.apply_chat_template(
            body["messages"], tokenize=True, return_dict=False, **kwargs
        )
        if (
            ids[0] != 10
            or ids != direct
            or tokenizer.encode(prompt, add_special_tokens=True) != ids
        ):
            raise ValueError(f"Reference tokenization differs for {name}")
        results.append({"name": name, "prompt": prompt, "tokens": ids})
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "folder", type=Path, help="directory with the pinned NVIDIA reference files"
    )
    cli.add_argument(
        "output", type=Path, help="new, private JSON file for the reference sequences"
    )
    args = cli.parse_args()
    data = reference(args.folder.resolve())
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, separators=(",", ":"))
        file.write("\n")
    print(
        len(data),
        "cases",
        len({tuple(row["tokens"]) for row in data}),
        "distinct sequences",
    )
    print("SHA-256", hashlib.sha256(args.output.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
