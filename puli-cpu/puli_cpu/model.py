"""Puli's packed projection layout, causal attention and single-sequence decoder."""

from __future__ import annotations

import json
from contextlib import nullcontext

import ml_dtypes
import numpy as np
from safetensors import safe_open

from ._kernels import Linear, hadamard

NORM = (
    "input_layernorm",
    "post_attention_layernorm",
    "pre_feedforward_layernorm",
    "post_feedforward_layernorm",
)
PROJ = {
    "q": "self_attn.q_proj",
    "k": "self_attn.k_proj",
    "v": "self_attn.v_proj",
    "gate": "self_attn.gate_proj",
    "o": "self_attn.o_proj",
    "up": "mlp.up_proj",
    "mlp_gate": "mlp.gate_proj",
    "down": "mlp.down_proj",
}
D = 128
GROUPS = 2
QUERY_HEADS = 32
STOP = {200001, 200008}


def rms(x, eps=1e-5):
    return x / np.sqrt(np.mean(np.square(x), axis=-1, keepdims=True) + eps)


def sigmoid(x):
    return 1 / (1 + np.exp(np.clip(-x, -80, 80)))


def projection(name, weights, aux, layer=None, *, compact=False):
    key = name + ".weight"
    base = f"{layer}.{key}" if layer is not None else key
    q = weights.get_tensor(key + ".q")
    s = aux.get_tensor(base + ".s")
    d = aux.get_tensor(base + ".d").astype("f")
    if key + ".g" in weights.keys():  # noqa: SIM118 - safe_open is not iterable.
        build = Linear.compact if compact else Linear.ternary
        return build(
            q,
            s,
            weights.get_tensor(key + ".g"),
            weights.get_tensor(key + ".r").astype("f"),
            d,
        )
    return Linear.quantized(q, s.astype("f"), d)


def load_layer(directory, aux, i, *, compact=False):
    from .mapped import PackedFile

    path = directory / f"layer-{i:02}.st"
    reader = (
        nullcontext(PackedFile(path)) if compact else safe_open(path, framework="np")
    )
    with reader as file:
        matrices = {
            key: projection(name, file, aux, i, compact=compact)
            for key, name in PROJ.items()
        }
    for name in NORM:
        x = aux.get_tensor(f"{i}.{name}.weight")
        if x.dtype != ml_dtypes.bfloat16 or x.shape != (6656,):
            raise ValueError("Unexpected normalization weights")
        matrices[name] = x.astype("f") + 1
    return matrices


def embed_rows(file, ids):
    key = "model.language_model.embed_tokens.weight"
    q = file.get_slice(key + ".q")
    s = file.get_slice(key + ".s")
    return embed_tables(q, s, file.get_tensor(key + ".d"), ids)


def embed_tables(q, s, d, ids):
    # Read only requested token rows. The embedding table is over 500 MB.
    rows = np.stack([q[int(i)] for i in ids]).reshape(len(ids), -1, 3).astype(np.uint32)
    scales = np.stack([s[int(i)] for i in ids]).astype("f")
    codes = rows[:, :, 0] | rows[:, :, 1] << 8 | rows[:, :, 2] << 16
    vals = ((codes[:, :, None] >> (3 * np.arange(8, dtype=np.uint32))) & 7).astype(
        "f"
    ) - 3.5
    x = (vals.reshape(len(ids), -1, 64) * scales[:, :, None]).reshape(len(ids), -1)
    return rms(hadamard(x) * d.astype("f"))


def rope(x, pos, theta):
    half = D // 2
    angles = np.arange(pos, pos + len(x))[:, None, None] * theta ** (
        -np.arange(half) / half
    )
    c, s = np.cos(angles).astype("f"), np.sin(angles).astype("f")
    a, b = x[:, :, :half], x[:, :, half:]
    return np.concatenate([a * c - b * s, a * s + b * c], axis=-1)


class Cache:
    """One sequence. Bound the rotating layers to their trained sliding window."""

    def __init__(self, limit, window=0):
        self.window = window
        self.limit = limit
        self.length = 0
        self.offset = 0
        self.keys = np.empty((min(window or limit, limit), GROUPS, D), dtype=np.float32)
        self.values = np.empty_like(self.keys)

    def append(self, k, v):
        count = len(k)
        if count == 0 or self.offset + count > self.limit:
            raise ValueError("Input exceeds the requested context")
        end = self.length + count
        if end <= len(self.keys):
            self.keys[self.length : end] = k
            self.values[self.length : end] = v
            keys, values = self.keys[:end], self.values[:end]
        else:
            # Keep all keys needed by the first query of a batch until attention finishes.
            keys = np.concatenate((self.keys[: self.length], k))
            values = np.concatenate((self.values[: self.length], v))
            self.keys[:] = keys[-len(self.keys) :]
            self.values[:] = values[-len(self.keys) :]
        self.length = min(end, len(self.keys))
        self.offset += count
        return keys, values


def attention(q, k, v, cache, theta):
    if theta:
        q, k = rope(q, cache.offset, theta), rope(k, cache.offset, theta)
    keys, values = cache.append(k, v)
    grouped = q.reshape(len(q), GROUPS, QUERY_HEADS // GROUPS, D)
    scores = np.einsum("tghd,sgd->tghs", grouped, keys) / np.float32(np.sqrt(D))
    if len(q) > 1 or len(keys) > cache.length:
        end = np.arange(len(keys) - len(q), len(keys))[:, None]
        distance = end - np.arange(len(keys))[None, :]
        hidden = distance < 0
        if cache.window:
            hidden |= distance >= cache.window
        np.copyto(scores, -np.inf, where=hidden[:, None, None, :])
    weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    weights /= weights.sum(axis=-1, keepdims=True)
    return np.einsum("tghs,sgd->tghd", weights, values).reshape(len(q), -1)


def forward(x, layer, cache, theta, threads, precise):
    def linear(name, z):
        return layer[name].evaluate(
            np.ascontiguousarray(z, dtype="f"), threads, precise
        )

    h = rms(x) * layer["input_layernorm"]
    q = rms(linear("q", h).reshape(-1, QUERY_HEADS, D)) * np.float32(3.87)
    k = rms(linear("k", h).reshape(-1, GROUPS, D))
    v = linear("v", h).reshape(-1, GROUPS, D)
    attended = attention(q, k, v, cache, theta)
    mixed = linear("o", attended * sigmoid(linear("gate", h)))
    x = x + rms(mixed, 1e-8) * layer["post_attention_layernorm"]
    h = rms(x) * layer["pre_feedforward_layernorm"]
    gate = linear("mlp_gate", h)
    ff = linear("down", (gate * sigmoid(gate)) * linear("up", h))
    return x + rms(ff, 1e-8) * layer["post_feedforward_layernorm"]


class Model:
    def __init__(
        self, directory, threads, precise, progress=None, *, mapped=False, compact=False
    ):
        self.directory, self.threads, self.precise = directory, threads, precise
        cfg = json.loads((directory / "config.json").read_bytes())["text_config"]
        self.config = cfg
        self.embeddings = None
        if compact:
            from .mapped import load_compact

            if mapped:
                raise ValueError("Use one weight layout at a time.")
            self.layers, self.head, self.norm, self.embeddings = load_compact(
                directory, progress
            )
            return
        if mapped:
            from .mapped import load

            self.layers, self.head, self.norm, self.embeddings = load(directory)
            return
        self.layers = []
        # Load the output projection first to free transient buffers before the 52 layers.
        with safe_open(directory / "head.st", framework="np") as head:
            self.head = projection("lm_head", head, head)
            self.norm = head.get_tensor("model.language_model.norm.weight").astype("f")
        with safe_open(directory / "scales.st", framework="np") as aux:
            for i in range(cfg["num_hidden_layers"]):
                self.layers.append(load_layer(directory, aux, i))
                if progress:
                    progress(i + 1)

    def cache(self, limit):
        if not 1 <= limit <= self.config["max_position_embeddings"]:
            raise ValueError("Invalid context length")
        return [
            Cache(
                limit,
                self.config["sliding_window"] if kind == "sliding_attention" else 0,
            )
            for kind in self.config["layer_types"]
        ]

    def process(self, ids, caches, *, last_only=True, logits_required=True):
        if (
            not len(ids)
            or len(ids) > 128
            or any(i < 0 or i >= self.config["vocab_size"] for i in ids)
        ):
            raise ValueError("Supply 1 to 128 valid token IDs per batch")
        if self.embeddings is None:
            with safe_open(
                self.directory / "embedding.st", framework="np"
            ) as embeddings:
                x = embed_rows(embeddings, ids)
        else:
            x = embed_tables(*self.embeddings, ids)
        for layer, cache, theta in zip(
            self.layers, caches, self.config["layer_rope_theta"], strict=True
        ):
            x = forward(x, layer, cache, theta, self.threads, self.precise)
        if not logits_required:
            return None
        x = rms(x[-1:] if last_only else x) * self.norm
        logits = self.head.evaluate(
            np.ascontiguousarray(x, dtype="f"), self.threads, self.precise
        )
        cap = self.config["final_logit_softcapping"]
        scores = cap * np.tanh(logits * (self.config["output_multiplier"] / cap))
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite logits")
        return scores


def sample(scores, temperature, rng):
    if temperature == 0:
        return int(scores.argmax())
    candidates = np.argpartition(-scores, 63)[:64]
    candidates = candidates[np.argsort(-scores[candidates])]
    logits = scores[candidates].astype(float)
    probs = np.exp((logits - logits[0]) / temperature)
    size = int(np.searchsorted(np.cumsum(probs), 0.95 * probs.sum())) + 1
    return int(rng.choice(candidates[:size], p=probs[:size] / probs[:size].sum()))


class Prefix:
    """A fixed template shared by independent prompts in one local session."""

    def __init__(self, model, ids):
        if not 0 < len(ids) <= 512:
            raise ValueError("Unexpected template length")
        self.ids = tuple(ids)
        self.model = model
        self.saved = model.cache(len(ids))
        # The Puli 1.5 system prefix exceeds the 128-token kernel limit.
        for begin in range(0, len(ids), 128):
            model.process(ids[begin : begin + 128], self.saved, logits_required=False)

    def restore(self, model, prompt, caches):
        size = len(self.ids)
        if (
            self.model is not model
            or len(prompt) <= size
            or tuple(prompt[:size]) != self.ids
        ):
            raise ValueError("Prompt does not match the cached template.")
        for dest, old in zip(caches, self.saved, strict=True):
            if old.offset != size or old.length != size or dest.offset:
                raise ValueError("Unexpected template cache state")
            dest.append(old.keys[:size], old.values[:size])
        return size


def generate(model, prompt, limit, temperature, seed, prefix=None):
    rng = np.random.default_rng(seed)
    cache = model.cache(len(prompt) + limit)
    offset = prefix.restore(model, prompt, cache) if prefix is not None else 0
    for begin in range(offset, len(prompt), 64):
        scores = model.process(
            prompt[begin : begin + 64], cache, logits_required=begin + 64 >= len(prompt)
        )
    for i in range(limit):
        result = sample(scores[-1], temperature, rng)
        yield result
        if result in STOP or i + 1 == limit:
            return
        scores = model.process([result], cache)
