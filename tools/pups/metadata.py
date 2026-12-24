"""Generate metadata from Loyal's config, tokenizer and exact 64-bit PLE constants."""

from __future__ import annotations

import json
import struct
import tempfile
from pathlib import Path

import gguf
from layout import split_fields
from safetensors import safe_open
from weights import REPO, REV, SOURCE, WORK, require, sources, verify


def vocabulary(writer, path, config, template, generation):
    src = json.loads(path.read_bytes())
    model = src["model"]
    require(
        model["type"] == "BPE" and model["ignore_merges"],
        "Expected the Qwen4 tokenizer",
    )
    n = config["vocab_size"]
    values = [f"[PAD{i}]" for i in range(n)]
    types = [5] * n
    for s, i in model["vocab"].items():
        values[i] = s
        types[i] = 1
    for token in src["added_tokens"]:
        i = token["id"]
        values[i] = token["content"]
        types[i] = 3
    require(
        n == 248320 and types.count(1) == 248044 and types.count(3) == 33,
        "Unexpected vocabulary",
    )
    merges = model["merges"]
    require(
        len(merges) == 247587 and all(isinstance(m, str) for m in merges),
        "Unexpected merges",
    )
    writer.add_string("tokenizer.ggml.model", "gpt2")
    writer.add_string("tokenizer.ggml.pre", "qwen4")
    writer.add_token_list(values)
    writer.add_token_types(types)
    writer.add_token_merges(merges)
    eos = generation["eos_token_id"][0]
    padding = generation["pad_token_id"]
    require(
        values[eos] == "<|im_end|>" and values[padding] == "<|endoftext|>",
        "Invalid EOG",
    )
    writer.add_uint32("tokenizer.ggml.eos_token_id", eos)
    writer.add_uint32("tokenizer.ggml.padding_token_id", padding)
    for k in ("add_bos_token", "add_eos_token", "clean_spaces"):
        writer.add_bool("tokenizer.ggml." + k, False)
    writer.add_string("tokenizer.chat_template", template.read_text())


def architecture(w, cfg, small):
    hp = cfg["text_config"]
    require(
        cfg["model_type"] == "qwen4_moe" and hp["num_hidden_layers"] == 40,
        "Wrong architecture",
    )
    # The source config mentions an optional MTP layer, but this release
    # only ships the 40 trunk layers. Do not advertise missing weights.
    keys = {
        "block_count": "num_hidden_layers",
        "context_length": "max_position_embeddings",
        "embedding_length": "hidden_size",
        "attention.head_count": "num_attention_heads",
        "attention.head_count_kv": "num_key_value_heads",
        "attention.key_length": "head_dim",
        "attention.value_length": "head_dim",
        "expert_count": "num_experts",
        "expert_used_count": "num_experts_per_tok",
        "expert_feed_forward_length": "moe_intermediate_size",
        "expert_shared_feed_forward_length": "shared_expert_intermediate_size",
        "ssm.conv_kernel": "linear_conv_kernel_dim",
        "ssm.state_size": "linear_key_head_dim",
        "ssm.group_count": "linear_num_key_heads",
        "ssm.time_step_rank": "linear_num_value_heads",
        "full_attention_interval": "full_attention_interval",
        "hyper_connection.count": "hc_count",
        "hyper_connection.low_rank": "hc_lowrank",
        "attention.indexer.head_count": "indexer_n_heads",
        "attention.indexer.key_length": "indexer_head_dim",
        "attention.indexer.top_k": "indexer_budget",
        "ple.ngram_size": "ngram_size",
        "ple.heads_per_ngram": "heads_per_ngram",
        "ple.conv_kernel": "ple_conv_kernel_size",
        "ple.eos_token_id": "eos_token_id",
    }
    for k, field in keys.items():
        w.add_uint32("qwen4exp." + k, hp[field])
    w.add_uint32("qwen4exp.ple.image_token_id", cfg["image_token_id"])
    w.add_uint32(
        "qwen4exp.ssm.inner_size",
        hp["linear_num_value_heads"] * hp["linear_value_head_dim"],
    )
    w.add_uint32("qwen4exp.embedding_length_per_layer_input", 128)
    rope = hp["rope_parameters"]
    w.add_uint32(
        "qwen4exp.rope.dimension_count",
        int(hp["head_dim"] * rope["partial_rotary_factor"]),
    )
    w.add_float32("qwen4exp.rope.freq_base", float(rope["rope_theta"]))
    w.add_float32("qwen4exp.attention.layer_norm_rms_epsilon", hp["rms_norm_eps"])
    w.add_rope_dimension_sections([*rope["mrope_section"], 0])
    recurrent = [t == "linear_attention" for t in hp["layer_types"]]
    require(
        len(recurrent) == 40 and sum(recurrent) == 30, "Unexpected recurrent layers"
    )
    w.add_recurrent_layers(recurrent)
    w.add_attention_compress_ratios(
        [0 if x else hp["indexer_compress_ratio"] for x in recurrent]
    )
    w.add_ple_layers([i - 1 for i in hp["ple_layer_ids"]])
    prefix = "model.language_model.layers.1.ple.ple_embedding."
    with safe_open(small, framework="np") as raw:
        for name, add in (
            ("layer_multipliers", w.add_ple_layer_multipliers),
            ("ngram_heads_offsets", w.add_ple_head_offsets),
            ("ngram_heads_vocab_sizes", w.add_ple_head_vocab_sizes),
        ):
            values = raw.get_tensor(prefix + name)
            require(values.dtype.name == "int64", "PLE indices must stay integral")
            add(values.tolist())


def fields():
    pins = sources()

    def get(n):
        return verify(SOURCE / n, pins[n])

    config = json.loads(get("config.json").read_bytes())
    generation = json.loads(get("generation_config.json").read_bytes())
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        path = Path(tmp) / "fields.gguf"
        w = gguf.GGUFWriter(path, "qwen4exp")
        for key, value in {
            "type": "model",
            "name": "Pack of Pups 35B A3B IQ2_XS Mix",
            "author": "LoyalAI",
            "license": "apache-2.0",
            "quantized_by": "paulccg",
            "source.url": f"https://huggingface.co/{REPO}/tree/{REV}",
        }.items():
            w.add_string("general." + key, value)
        w.add_uint32("general.quantization_version", 2)
        w.add_file_type(int(gguf.LlamaFileType.MOSTLY_IQ2_XS))
        w.add_int32("general.sampling.top_k", generation["top_k"])
        w.add_float32("general.sampling.top_p", generation["top_p"])
        w.add_float32("general.sampling.temp", generation["temperature"])
        w.add_float32("general.sampling.min_p", 0.0)
        architecture(w, config, get("small.safetensors"))
        vocabulary(
            w,
            get("tokenizer.json"),
            config["text_config"],
            get("chat_template.jinja"),
            generation,
        )
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.close()
        raw = path.read_bytes()
    magic, version, nt, nk = struct.unpack_from("<4sIQQ", raw)
    require((magic, version, nt) == (b"GGUF", 3, 0), "Unexpected metadata header")
    return raw[24:] + split_fields(1), nk + 3
