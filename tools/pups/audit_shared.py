"""Check the first split against the source, without the converter's projection map."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from contextlib import ExitStack

import ml_dtypes
import numpy as np
from gguf import GGUFReader, dequantize
from layout import file
from safetensors import safe_open
from weights import SOURCE, WORK, Matrix, Q, config, digest, encode, library, require


def routes():
    # Build in the opposite direction to trunk.py. Keys and row boundaries
    # here are those of the pinned 40-layer checkpoint.
    root = "model.language_model."
    mapping = {
        "token_embd.weight": [root + "embed_tokens.weight"],
        "output.weight": ["lm_head.weight"],
        "output_hc_norm.weight": [root + "hyper_connection_mixer.hc_norm.weight"],
    }
    for part in ("down", "up"):
        mapping[f"output_hc_{part}.weight"] = [
            root + f"hyper_connection_mixer.input_mix_weight_{part}.weight"
        ]
    for i in range(40):
        names = {
            "ffn_gate_inp": ["mlp.gate"],
            "ffn_gate_inp_shexp": ["mlp.shared_expert_gate"],
        }
        for part in ("gate", "down", "up"):
            names[f"ffn_{part}_shexp"] = [f"mlp.shared_expert.{part}_proj"]
        for dst, src in (("attn", "attn"), ("ffn", "mlp")):
            prefix = src + "_hyper_connection."
            names[f"hc_{dst}_norm"] = [prefix + "hc_norm"]
            names[f"hc_{dst}_down_inject"] = [
                prefix + "input_mix_weight_down",
                prefix + "block_inject_weight",
            ]
            names[f"hc_{dst}_up"] = [prefix + "input_mix_weight_up"]
        source = root + f"layers.{i}."
        if i == 1:
            for n in ("conv1d", "key", "value", "norm_key", "norm_query", "norm_conv"):
                names["ple_" + n] = [
                    "ple." + n + ("_proj" if n in ("key", "value") else "")
                ]
        if (i + 1) % 4:
            mapping[f"blk.{i}.ssm_a"] = [source + "linear_attn.A_log"]
            mapping[f"blk.{i}.ssm_dt.bias"] = [source + "linear_attn.dt_bias"]
            names.update(
                {
                    "ssm_norm": ["linear_attn.norm"],
                    "ssm_out": ["linear_attn.out_proj"],
                    "ssm_conv1d": ["linear_attn.conv1d"],
                    "ssm_beta_alpha": [
                        "linear_attn.in_proj_b",
                        "linear_attn.in_proj_a",
                    ],
                    "attn_qkv_gate": [
                        "linear_attn.in_proj_qkv",
                        "linear_attn.in_proj_z",
                    ],
                }
            )
        else:
            for part in ("k", "q", "v", "o"):
                n = "output" if part == "o" else part
                names[f"attn_{n}"] = [f"self_attn.{part}_proj"]
            for part in ("k", "q"):
                names[f"attn_{part}_norm"] = [f"self_attn.{part}_norm"]
                names[f"indexer.{part}_norm"] = [f"self_attn.indexer.{part}_layernorm"]
                names[f"indexer.{part}_proj"] = ["self_attn.indexer.index_qk_proj"]
        for name, keys in names.items():
            mapping[f"blk.{i}.{name}.weight"] = [source + k + ".weight" for k in keys]
    return mapping


def original(reader, key, width, lo, hi):
    # The source aligns every row to whole 128-element groups.
    a, b = lo * width, hi * width
    q = reader.get_slice(key + ".q")[a:b].astype(np.int16)
    d = reader.get_slice(key + ".s")[a // 128 : b // 128].astype(np.float32)
    return ((q - 127) * np.maximum(d, 1e-8).repeat(128)).reshape(hi - lo, width)


def untile(row, width):
    block, lane = divmod(row, width)
    return (block % 16 * 2 + block // 16) * width + lane


def reference(inputs, key, shape, take=None):
    small, shared, embeddings = inputs
    get = (
        embeddings
        if key in ("lm_head.weight", "model.language_model.embed_tokens.weight")
        else shared
    )
    if key in set(small.keys()):
        raw = small.get_tensor(key)
        require(raw.dtype == ml_dtypes.bfloat16, "Unexpected source dtype")
        matrix = raw.astype(np.float32).squeeze()
    elif take is None:
        matrix = original(get, key, shape[-1], 0, shape[0]).squeeze()
    else:
        matrix = np.concatenate(
            [original(get, key, shape[-1], row, row + 1) for row in take]
        )
    if ".linear_attn." in key:
        if key.endswith("conv1d.weight"):
            rows = [*range(4096), *(4096 + untile(i, 128) for i in range(4096))]
            matrix = matrix[rows]
        if key.endswith(("dt_bias", "A_log", "in_proj_a.weight", "in_proj_b.weight")):
            matrix = matrix[[untile(i, 1) for i in range(32)]]
        if key.endswith("A_log"):
            matrix = -np.exp(matrix)
        if key.endswith("out_proj.weight"):
            matrix = matrix[:, [untile(i, 128) for i in range(4096)]]
    elif "norm" in key:
        matrix += 1
    if take is not None and key in set(small.keys()):
        return matrix[take]
    return matrix


def selected(name, keys, shapes, sample, inputs):
    # Resolve each destination row to a source tensor and row index. Cover
    # both sides of each fusion, value-head permutation and indexer split.
    found = []
    for row in sample:
        key = keys[0]
        if len(keys) == 2 and row >= shapes[key][0]:
            row -= shapes[key][0]
            key = keys[1]
        if name.endswith(".indexer.k_proj.weight"):
            row += 512
        if key.endswith("in_proj_z.weight"):
            row = untile(row, 128)
        if key.endswith("in_proj_qkv.weight") and row >= 4096:
            row = 4096 + untile(row - 4096, 128)
        found.append(reference(inputs, key, shapes[key], [row]))
    return np.concatenate(found)


def check_meta(reader, small):
    fields = reader.fields

    def read(key):
        return fields[key].contents()

    for key, value in {
        "general.architecture": "qwen4exp",
        "general.license": "apache-2.0",
        "qwen4exp.block_count": 40,
        "qwen4exp.expert_count": 256,
        "qwen4exp.expert_used_count": 8,
        "split.count": 3,
        "split.no": 0,
        "split.tensors.count": 882,
        "tokenizer.chat_template": (SOURCE / "chat_template.jinja").read_text(),
    }.items():
        require(read(key) == value, key)
    require("qwen4exp.nextn_predict_layers" not in fields, "Unexpected MTP")
    for k in ("ngram_heads_offsets", "ngram_heads_vocab_sizes", "layer_multipliers"):
        src = small.get_tensor("model.language_model.layers.1.ple.ple_embedding." + k)
        require(
            src.dtype == np.int64
            and read("qwen4exp.ple." + k.replace("ngram_heads_", "head_"))
            == src.tolist(),
            k,
        )
    vocab = json.loads((SOURCE / "tokenizer.json").read_bytes())
    original_tokens = {idx: text for text, idx in vocab["model"]["vocab"].items()}
    original_tokens.update({t["id"]: t["content"] for t in vocab["added_tokens"]})
    tokens = read("tokenizer.ggml.tokens")
    require(
        len(tokens) == 248320
        and all(
            tokens[i] == original_tokens.get(i, f"[PAD{i}]") for i in range(len(tokens))
        ),
        "Token IDs",
    )
    require(read("tokenizer.ggml.merges") == vocab["model"]["merges"], "Merge order")
    return len(tokens)


def main():
    report = json.loads((WORK / "trunk.json").read_bytes())
    shape = config()["shapes"]
    expected = routes()
    keys = {k for names in expected.values() for k in names}
    require(
        keys == {k for k in shape if ".ple_embedding." not in k} and len(keys) == 891,
        "Wrong source keys",
    )
    path = file(1)
    require(digest(path) == report["sha256"], "Split 1 changed")
    g = GGUFReader(str(path))
    lib = library()
    fit = Matrix("unsloth")
    stats = Counter()
    require(len(g.tensors) == len(expected) == 761, "Unexpected directory")
    with ExitStack() as stack:
        inputs = [
            stack.enter_context(safe_open(SOURCE / p, framework="np"))
            for p in (
                "small.safetensors",
                "shared.safetensors",
                "embeddings.safetensors",
            )
        ]
        stats["token_ids"] = check_meta(g, inputs[0])
        for tensor in g.tensors:
            name = tensor.name
            src = expected.pop(name)
            item = report["shared"][name]
            kind = tensor.tensor_type
            require(item["sha256"] == hashlib.sha256(tensor.data).hexdigest(), name)
            require(
                item["kind"] == kind.name
                and item["shape"] == list(reversed(tensor.shape.tolist())),
                name,
            )
            if kind == Q.F32:
                x = np.concatenate([reference(inputs, k, shape[k]) for k in src])
                require(np.array_equal(x, tensor.data), name)
                stats["f32_values"] += x.size
                stats["f32_tensors"] += 1
                continue
            rows, width = item["shape"]
            sample = sorted(
                {
                    0,
                    rows - 1,
                    rows // 2,
                    rows // 3,
                    *(
                        b + d
                        for b in (128, 256, 2048, 4096, 6144, 8192, 10240)
                        for d in (-1, 0)
                        if b + d < rows
                    ),
                }
            )
            x = selected(name, src, shape, sample, inputs)
            w = fit.get(name, 1, width)[0] if name + ".in_sum2" in fit.data else None
            code, back = encode(lib, x, kind, w)
            saved = np.asarray(tensor.data[sample])
            require(np.array_equal(saved, code), "Source row mismatch in " + name)
            decoded = dequantize(saved, kind)
            require(
                np.allclose(decoded, back, rtol=2e-6, atol=1e-7),
                "Decoder mismatch in " + name,
            )
            stats["sampled_values"] += x.size
            stats["sampled_rows"] += len(sample)
            stats["quantized_tensors"] += 1
    require(not expected, "Missing shared tensors")
    print(
        json.dumps(
            {"sha256": report["sha256"], "source_tensors": len(keys), **stats}, indent=2
        )
    )


if __name__ == "__main__":
    main()
