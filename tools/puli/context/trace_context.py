"""Trace pinned Puli 1.5 input limits on CPU with real tokenization and PyTorch meta tensors."""

from __future__ import annotations

import argparse
import ast
import json
import sys
import types
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from transformers.models.muse_glimmer.configuration_muse_glimmer import (
    MuseGlimmerTextConfig,
)
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerTextModel,
    apply_rotary_pos_emb,
)

if __package__:
    from . import long_prompt as lp
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import long_prompt as lp

require = lp.require
BLOCK = 2048
FULL = {i for i in range(3, 52, 4)}
MODE = "Real tokenizer. CPU trace of runner code and tensor shapes only. No weights, GPU allocation or answers."


def load_code(folder):
    """Only use selected methods and assignments from the checksum-pinned revision."""
    hashes = lp.verify(folder)

    def parse(name):
        return ast.parse(lp.read(folder / name, hashes[name]), name).body

    def compile_part(nodes, name):
        return compile(ast.Module(nodes, type_ignores=[]), name, "exec")

    def assignments(name, names):
        (main,) = (
            n
            for n in parse(name)
            if isinstance(n, ast.FunctionDef) and n.name == "main"
        )
        nodes = [
            n
            for n in main.body
            if isinstance(n, ast.Assign)
            and isinstance(n.targets[0], ast.Name)
            and n.targets[0].id in names
        ]
        require(
            [node.targets[0].id for node in nodes] == names,
            "Check upstream token budgeting code",
        )
        return compile_part(nodes, name)

    scope = {"torch": torch, "F": F, "apply_rotary_pos_emb": apply_rotary_pos_emb}
    for path, target, methods in [
        ("fa.py", "Flash", ["forward"]),
        ("streaming.py", "Stream", ["__init__", "advance", "_step"]),
    ]:
        (node,) = (
            n for n in parse(path) if isinstance(n, ast.ClassDef) and n.name == target
        )
        node.body = [
            f for f in node.body if isinstance(f, ast.FunctionDef) and f.name in methods
        ]
        require(
            [m.name for m in node.body] == methods,
            "Check upstream stream implementation",
        )
        exec(compile_part([node], path), scope)  # noqa: S102
    text = json.loads(lp.read(folder / "config.json", hashes["config.json"]))[
        "text_config"
    ]
    require(
        text["max_position_embeddings"] == lp.MAX
        and text["sliding_window"] == BLOCK
        and len(text["layer_types"]) == 52
        and {i for i, t in enumerate(text["layer_types"]) if t == "full_attention"}
        == FULL,
        "Changed model layout",
    )
    return types.SimpleNamespace(
        stream=scope["Stream"],
        text=text,
        free=assignments("chat.py", ["free"]),
        cuda=assignments("chat.py", ["count", "stream"]),
        apple=assignments("puli_mlx.py", ["room"]),
    )


def limits(code, model, ids):
    env = {"puli": types.SimpleNamespace(c=code.text), "ids": ids}
    exec(code.apple, env)  # noqa: S102
    room = env["room"]
    env = {
        "a": types.SimpleNamespace(max_tokens=lp.REPLY),
        "m": model,
        "ids": torch.tensor([ids]),
        "head": None,
        "Stream": code.stream,
    }
    exec(code.free, env)  # noqa: S102
    require(
        room == 131072 - len(ids) and env["free"] == lp.MAX - len(ids),
        "Unexpected prompt limits",
    )
    if env["free"] > 0:
        exec(code.cuda, env)  # noqa: S102
    count = env.get("count", 0)
    require(count == min(lp.MAX - len(ids), lp.REPLY), "Unexpected CUDA reply budget")
    return {
        "mlx_reply_tokens": max(0, min(room, lp.REPLY)),
        "cuda_reply_tokens": count,
    }, env.get("stream")


def replay(stream, ids, chunk):
    """Run Stream.advance on real token IDs. Count rows at _step instead of computing them."""
    trace = type(stream)(stream.model, None, stream.end)
    sizes = Counter()

    def step(part):
        length = part.shape[1]
        require(
            torch.equal(part, ids[:, trace.at : trace.at + length]),
            "Input changed during replay",
        )
        sizes[length] += 1
        trace.at += length
        trace.cache[0] = (None, None)

    trace._step = step
    for incoming in ids.split(chunk, dim=1):
        trace.advance(incoming)
    require(trace.at == ids.shape[1], "Incomplete replay")
    return {
        "prefill": chunk,
        "step_calls": sum(sizes.values()),
        "step_tokens": sum(n * v for n, v in sizes.items()),
    }


def check_cache(stream, h):
    n = stream.at
    require(
        h.is_meta and h.shape == (1, 1, 6656) and len(stream.cache) == 52,
        "Check hidden state",
    )
    for i, pair in enumerate(stream.cache):
        length = stream.end if i in FULL else min(n, BLOCK - 1)
        require(
            len(pair) >= 2
            and all(
                t.is_meta
                and t.dtype == torch.bfloat16
                and t.shape == (1, length, 2, 128)
                for t in pair[:2]
            ),
            "Unexpected cache layout",
        )
    return sum(t.nbytes for i in FULL for t in stream.cache[i][:2])


@torch.inference_mode()
def measure(folder, n, seed, full):
    code = load_code(folder)
    tok = lp.tokenizer(folder)
    text, ids, info = lp.build(tok, n, seed)
    del tok, text
    config = MuseGlimmerTextConfig(**code.text)
    config._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = MuseGlimmerTextModel(config).to(dtype=torch.bfloat16).eval()
    result = dict(
        schema=1,
        mode=MODE,
        credit=lp.CREDIT,
        revision=lp.REVISION,
        torch=torch.__version__,
        transformers=transformers.__version__,
        current_date=lp.DATE,
        **info,
    )
    counts, stream = limits(code, model, ids)
    result.update(counts)
    if stream is None:
        return result
    require(stream.end == n + counts["cuda_reply_tokens"], "Unexpected end")
    real = torch.tensor([ids])
    result["chunk_trace"] = [replay(stream, real, i) for i in (128, 1024, BLOCK)]
    require(
        result["chunk_trace"][-1]["step_tokens"] == n, "A complete block was replayed"
    )
    result["total_positions"] = stream.end
    if full:
        total, steps = 0, 0
        for part in real.split(BLOCK, dim=1):
            h = stream.advance(part.to(device="meta"))
            total += part.shape[1]
            steps += 1
            require(
                total == stream.at and check_cache(stream, h) == 13312 * stream.end,
                "Check prefill state",
            )
        require(
            total == n and steps == result["chunk_trace"][-1]["step_calls"],
            "Incomplete shape trace",
        )
        # A synthetic single-token step exercises the transition to decoding.
        h = stream._step(torch.empty((1, 1), device="meta", dtype=torch.long))
        size = check_cache(stream, h)
        require(
            size == 13312 * stream.end and stream.at == n + 1, "Unexpected decode step"
        )
        result["meta_trace"] = {
            "layers": 52,
            "full_layers": len(FULL),
            "full_kv_bytes": size,
            "prefill_tokens": total,
            "prefill_steps": steps,
            "prefill": BLOCK,
            "synthetic_decode_steps": 1,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--tokens", type=int, required=True)
    parser.add_argument("--seed", type=int, default=25)
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Trace all layers of every input block, then one synthetic decode step",
    )
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    require(not a.out.exists(), "Use a new report path")
    print(lp.CREDIT, MODE, flush=True)
    row = measure(a.folder, a.tokens, a.seed, a.trace)
    with a.out.open("x") as f:
        json.dump(row, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    print(
        json.dumps(
            {
                k: v
                for k, v in row.items()
                if k
                in (
                    "prompt_tokens",
                    "mlx_reply_tokens",
                    "cuda_reply_tokens",
                    "meta_trace",
                )
            }
        )
    )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        raise SystemExit(f"trace_context: {exc}") from None
