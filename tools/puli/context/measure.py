"""Reproduce the full-attention reservation in Loyal's packed CUDA runner on a CPU.

Only verified configuration, source and tokenizer files are required. The stream
uses PyTorch meta tensors. No model weights, CUDA allocation or inference.
"""

import argparse
import ast
import hashlib
import json
import tempfile
import types
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoTokenizer
from transformers.models.muse_glimmer.configuration_muse_glimmer import (
    MuseGlimmerTextConfig,
)
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerTextModel,
    apply_rotary_pos_emb,
)

SOURCES = {
    "1.5": (
        "LoyalAI/Loyal-Puli-1.5-30B",
        "a3a0fa4d2e87904e685058327d790f532a07efcf",
        "ec050a1f22de9172e88a7d4a5b371649c4f59756fc738d239db758046d39b0cf",
    ),
    "1.0": (
        "LoyalAI/Loyal-Puli-30B",
        "c3f0671a235f6a97c7be62a547ed7cb2117b607a",
        "21507c0ac2432b6b07b52a54b263d9ec848880c1093ab4de5b957ea222f9913c",
    ),
}
LICENSE = "a9ea0204df7b1a1c83b3bdef4019e388167688846f3dfa71f941ef53f0da8db3"
BASE = "31b40c168a3f00c9ad4c4c480733b3329a11223fdd50b95d286350b3098cb30e"
PROMPT = "Why does ice float?"
DATE = "2026-12-24"


def checked(path, expected):
    with path.open("rb") as f:
        # Even the largest tokenizer in this check is under 32 MiB.
        raw = f.read(32 * 2**20 + 1)
    if len(raw) > 32 * 2**20 or hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"{path.name} differs from the pinned revision")
    return raw


def verified(directory, release):
    checked(directory / "LICENSE-NAL.txt", LICENSE)
    lines = checked(directory / "SHA256SUMS", SOURCES[release][2]).decode().splitlines()
    digests = {n: h for h, n in (ln.split("  ") for ln in lines)}
    return {
        name: checked(directory / name, digests[name])
        for name in (
            "config.json",
            "chat.py",
            "streaming.py",
            "chat_template.jinja",
            "tokenizer.json",
            "tokenizer_config.json",
        )
    }


def runner(code):
    # Execute only the verified limit calculation and the cache path on the
    # first prefill block. No import from the user's model directory.
    stream = next(
        n
        for n in ast.parse(code["streaming.py"]).body
        if isinstance(n, ast.ClassDef) and n.name == "Stream"
    )
    stream.body = [
        node
        for node in stream.body
        if isinstance(node, ast.FunctionDef) and node.name in ("__init__", "_step")
    ]
    scope = {"torch": torch, "F": F, "apply_rotary_pos_emb": apply_rotary_pos_emb}
    init_and_step = compile(
        ast.Module([stream], type_ignores=[]), "streaming.py", "exec"
    )
    exec(init_and_step, scope)  # noqa: S102 - the two pinned methods only
    main = next(
        n
        for n in ast.parse(code["chat.py"]).body
        if isinstance(n, ast.FunctionDef) and n.name == "main"
    )
    budget = [
        n
        for n in main.body
        if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id in ("free", "count", "stream")
    ]
    if [node.name for node in stream.body] != ["__init__", "_step"] or [
        n.targets[0].id for n in budget
    ] != ["free", "count", "stream"]:
        raise ValueError("Check upstream token budgeting code")
    return compile(ast.Module(budget, type_ignores=[]), "chat.py", "exec"), scope[
        "Stream"
    ]


@torch.inference_mode()
def measure(folder, release, base_config):
    code = verified(folder, release)
    if release == "1.5" and checked(base_config, BASE) != code["config.json"]:
        raise ValueError("Puli 1.5 and the supplied base configuration differ")
    config = MuseGlimmerTextConfig(**json.loads(code["config.json"])["text_config"])
    config._attn_implementation = "sdpa"
    budget, stream_type = runner(code)
    with torch.device("meta"):
        model = MuseGlimmerTextModel(config).to(dtype=torch.bfloat16).eval()
    # Transformers can discover extra files in a model directory. Only give
    # it the exact bytes that passed validation above.
    with tempfile.TemporaryDirectory() as tmp:
        for name in (
            "config.json",
            "chat_template.jinja",
            "tokenizer.json",
            "tokenizer_config.json",
        ):
            (Path(tmp) / name).write_bytes(code[name])
        tok = AutoTokenizer.from_pretrained(
            tmp, local_files_only=True, trust_remote_code=False
        )
    opts = (
        {"reasoning_effort": "low"}
        if release == "1.5"
        else {"reasoning_strength": "low"}
    )
    inputs = tok.apply_chat_template(
        [{"role": "user", "content": PROMPT}],
        tokenize=True,
        return_dict=False,
        add_generation_prompt=True,
        current_date=DATE,
        **opts,
    )
    if not 0 < len(inputs) < config.sliding_window:
        raise ValueError("Use a short prompt for the first-block check")
    ids = torch.empty((1, len(inputs)), device="meta", dtype=torch.long)
    result = []
    for limit in [256, 512, 2048, 131072 - len(inputs), None]:
        env = {
            "Stream": stream_type,
            "a": types.SimpleNamespace(max_tokens=limit),
            "ids": ids,
            "m": model,
            "head": None,
        }
        exec(budget, env)  # noqa: S102 - the three pinned assignments only
        stream = env["stream"]
        end = stream.end
        expected = (
            min(len(inputs) + limit, config.max_position_embeddings)
            if limit
            else config.max_position_embeddings
        )
        if end != expected:
            raise RuntimeError("Unexpected token budget")
        output = stream._step(ids)
        if not output.is_meta or stream.at != len(inputs):
            raise RuntimeError("Unexpected computation")
        full = [
            t
            for i, pair in enumerate(stream.cache)
            if config.layer_types[i] == "full_attention"
            for t in pair
        ]
        sliding = [
            t
            for i, pair in enumerate(stream.cache)
            if config.layer_types[i] == "sliding_attention"
            for t in pair
        ]
        if (
            len(full) != 26
            or len(sliding) != 78
            or any(
                t.dtype != torch.bfloat16 or not t.is_meta or t.shape != (1, n, 2, 128)
                for family, n in ((full, end), (sliding, len(inputs)))
                for t in family
            )
        ):
            raise RuntimeError("Check tensor shapes")
        size = sum(t.nbytes for t in full)
        if size != end * 13312:
            raise RuntimeError("Unexpected byte count")
        result.append(
            {
                "reply_cap": limit,
                "total_positions": end,
                "full_kv_bytes": size,
                "full_tensors": len(full),
                "first_block_sliding_bytes": sum(t.nbytes for t in sliding),
            }
        )
    return {
        "release": release,
        "model": SOURCES[release][0],
        "revision": SOURCES[release][1],
        "config_sha256": hashlib.sha256(code["config.json"]).hexdigest(),
        "max_positions": config.max_position_embeddings,
        "prompt_tokens": len(inputs),
        "results": result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--puli15", type=Path, required=True)
    parser.add_argument("--puli10", type=Path)
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    title = "Powered by Loyal Puli 1.5 by Loyal (https://loyal.ai)."
    if args.puli10:
        title += " Powered by Loyal Puli 30B by Loyal (https://loyal.ai)."
    print(title, flush=True)
    cases = [measure(args.puli15, "1.5", args.base_config)]
    if args.puli10:
        cases.append(measure(args.puli10, "1.0", args.base_config))
    for c in cases:
        print(
            c["release"],
            c["prompt_tokens"],
            [
                (r["reply_cap"], r["total_positions"], r["full_kv_bytes"])
                for r in c["results"]
            ],
        )
    report = {
        "credit": title,
        "mode": "PyTorch meta tensors, no CUDA device or model weights",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "prompt": PROMPT,
        "date": DATE,
        "strength": "low",
        "bytes_per_position": 13312,
        "cases": cases,
    }
    with args.output.open("x") as out:
        json.dump(report, out, sort_keys=True, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
