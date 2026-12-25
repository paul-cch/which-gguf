"""Checked source files and GGUF layout for Loyal Puli 30B and Loyal Puli 1.5."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import gguf
import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[2]
RELEASE = os.environ.get("PULI_RELEASE", "1.0")
if RELEASE not in {"1.0", "1.5"}:
    raise ValueError("Set PULI_RELEASE to 1.0 or 1.5")
WORK = Path(os.environ.get("WORKDIR", ROOT / ".work")).resolve() / (
    "puli" if RELEASE == "1.0" else "puli-1.5"
)
LABEL = "Loyal Puli 30B"
REPO = "LoyalAI/Loyal-Puli-30B"
REV = "4050012f91e3fb088446b4938b4fbb3553564bc0"
MANIFEST = "653cf2ffb831cb5c1bd9e1bedd394858b1ea7921a18c129bcb04260bf06a5f16"
if RELEASE == "1.5":
    LABEL = "Loyal Puli 1.5"
    REPO = "LoyalAI/Loyal-Puli-1.5-30B"
    REV = "a3a0fa4d2e87904e685058327d790f532a07efcf"
    MANIFEST = "ec050a1f22de9172e88a7d4a5b371649c4f59756fc738d239db758046d39b0cf"
# The two alternative 1.0 manifests change only the unused README entry.
# Preserve the original conversion revision in the GGUF metadata.
MANIFESTS = {MANIFEST}
if RELEASE == "1.0":
    MANIFESTS.update(
        {
            "21507c0ac2432b6b07b52a54b263d9ec848880c1093ab4de5b957ea222f9913c",
            "b27f69a8025511e55a0740a2b3ce112e934f89408a50e1f3af4d24f1f666726e",
        }
    )
else:
    # Puli 1.5 added the Mac runner and changed the model card only.
    MANIFESTS.add("1ef41c97c49dff981e2f828f0613efd0f9374fecd324878cbc6bcc74d3e97898")
NAL = "a9ea0204df7b1a1c83b3bdef4019e388167688846f3dfa71f941ef53f0da8db3"
BASE = f"https://huggingface.co/{REPO}"
CREDIT = f"Based on {LABEL} by Loyal (https://loyal.ai). Converted to mixed Q4_K_M GGUF by Which GGUF?"
NAME = REPO.split("/")[1] + "-Q4_K_M.gguf"
Q = gguf.GGMLQuantizationType


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source_directory(parser, args):
    if args.source_dir is None:
        return None
    if args.download or getattr(args, "stream", False):
        parser.error("Use --source-dir without --download or --stream.")
    folder = args.source_dir.expanduser().resolve()
    if not folder.is_dir() or WORK.resolve().is_relative_to(folder):
        parser.error("Choose an existing source directory separate from the output.")
    return folder


def fetch(name, expected, download, source=None):
    if Path(name).name != name or name in {"", ".", ".."}:
        raise ValueError("Invalid input name")
    if source is not None and download:
        raise ValueError("An external model directory is read-only.")
    path = (source or WORK) / name
    # Hub snapshots and the CUDA preparation folder may link to shared blobs.
    # Only follow them for a read-only source. Always verify the actual contents.
    if path.is_symlink() and source is None:
        raise ValueError(f"{name} must be a regular file in the conversion workspace")
    if path.exists():
        if not path.is_file() or sha(path) != expected:
            raise ValueError(f"{name} checksum mismatch")
        return path
    if source is not None:
        raise FileNotFoundError(f"Missing {name} in the source directory.")
    if not download:
        raise FileNotFoundError(
            f"{name} missing. Read the license before using --download."
        )
    part = path.with_suffix(path.suffix + ".part")
    if part.is_symlink():
        raise ValueError(f"Unexpected link at {part.name}")
    for attempt in range(3):
        try:
            with (
                requests.get(
                    f"{BASE}/resolve/{REV}/{name}", stream=True, timeout=(15, 75)
                ) as response,
                part.open("wb") as stream,
            ):
                response.raise_for_status()
                for block in response.iter_content(2**20):
                    if stream.tell() + len(block) > 720_000_000:
                        raise ValueError("Larger than the largest source shard")
                    stream.write(block)
        except requests.RequestException:
            if attempt == 2:
                raise RuntimeError(f"Unable to download {name}") from None
            time.sleep(2**attempt)
            continue
        if sha(part) != expected:
            raise ValueError(f"Digest mismatch for {name}")
        part.replace(path)
        return path
    raise RuntimeError("Download failed")


def inputs(download=False, source=None):
    if source is not None and download:
        raise ValueError("An external model directory is read-only.")
    WORK.mkdir(mode=0o700, parents=True, exist_ok=True)
    fetch("LICENSE-NAL.txt", NAL, download, source)
    path = (source or WORK) / "SHA256SUMS"
    if not path.exists():
        fetch("SHA256SUMS", MANIFEST, download, source)
    if not path.is_file() or (source is None and path.is_symlink()):
        raise ValueError("Expected a regular SHA256SUMS file")
    with path.open("rb") as stream:
        raw = stream.read(65537)
    if hashlib.sha256(raw).hexdigest() not in MANIFESTS:
        raise ValueError("Unknown SHA256SUMS for this Puli release")
    listing = raw.decode("utf-8").splitlines()
    hashes = {name: h for h, name in (line.split("  ") for line in listing)}
    for name in (
        "config.json",
        "generation_config.json",
        "chat_template.jinja",
        "tokenizer.json",
        "pack.json",
        "LICENSE",
        "USAGE_POLICY.md",
    ):
        fetch(name, hashes[name], download, source)
    return hashes


@dataclass(frozen=True)
class Tensor:
    dst: str
    src: str
    fmt: Q
    shape: tuple[int, ...]
    layer: int | None = None

    @property
    def nbytes(self):
        block, size = gguf.GGML_QUANT_SIZES[self.fmt]
        if self.shape[-1] % block:
            raise ValueError("Unaligned weight matrix")
        return math.prod(self.shape) // block * size

    @property
    def rope(self):
        return self.src in {"self_attn.q_proj.weight", "self_attn.k_proj.weight"}

    @property
    def file(self):
        if self.layer is not None:
            return f"layer-{self.layer:02}.st"
        return "embedding.st" if self.dst == "token_embd.weight" else "head.st"


def tensors():
    # Match the tensor precision choices in ggml-org's Muse Glimmer Q4_K_M.
    h, ff, attn, kv, vocab = 6656, 19968, 4096, 256, 202048
    yield Tensor("output.weight", "lm_head.weight", Q.Q8_0, (vocab, h))
    yield Tensor("output_norm.weight", "model.language_model.norm.weight", Q.F32, (h,))
    yield Tensor(
        "token_embd.weight",
        "model.language_model.embed_tokens.weight",
        Q.Q8_0,
        (vocab, h),
    )
    for layer in range(52):

        def row(target, source, shape, dtype=Q.F32, layer=layer):
            return Tensor(
                f"blk.{layer}.{target}.weight", source + ".weight", dtype, shape, layer
            )

        yield row("attn_gate", "self_attn.gate_proj", (attn, h), Q.Q8_0)
        yield row("attn_k", "self_attn.k_proj", (kv, h), Q.Q8_0)
        yield row("attn_k_norm", "k_norm", (128,))
        yield row("attn_norm", "input_layernorm", (h,))
        yield row("attn_output", "self_attn.o_proj", (h, attn), Q.Q8_0)
        yield row("attn_q", "self_attn.q_proj", (attn, h), Q.Q8_0)
        yield row("attn_q_norm", "q_norm", (128,))
        yield row("attn_v", "self_attn.v_proj", (kv, h), Q.Q8_0)
        yield row("ffn_down", "mlp.down_proj", (h, ff), Q.Q4_K)
        yield row("ffn_gate", "mlp.gate_proj", (ff, h), Q.Q4_K)
        yield row("ffn_norm", "pre_feedforward_layernorm", (h,))
        yield row("ffn_up", "mlp.up_proj", (ff, h), Q.Q4_K)
        yield row("post_attention_norm", "post_attention_layernorm", (h,))
        yield row("post_ffw_norm", "post_feedforward_layernorm", (h,))


def vocabulary(writer, directory=WORK):
    doc = json.loads((directory / "tokenizer.json").read_bytes())
    vocab = doc["model"]["vocab"]
    tokens = [None] * 202048
    types = [gguf.TokenType.NORMAL] * len(tokens)
    for token, idx in vocab.items():
        tokens[idx] = token
    for extra in doc["added_tokens"]:
        idx = extra["id"]
        tokens[idx] = extra["content"]
        types[idx] = (
            gguf.TokenType.CONTROL if extra["special"] else gguf.TokenType.USER_DEFINED
        )
    if None in tokens or tokens[200008] != "<|eot|>" or len(set(tokens)) != len(tokens):
        raise ValueError("Unexpected Muse Glimmer vocabulary")
    merges = [" ".join(pair) for pair in doc["model"]["merges"]]
    if len(merges) != 439802:
        raise ValueError("Unexpected merge count")
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("llama4")
    writer.add_token_list(tokens)
    writer.add_token_types(types)
    writer.add_token_merges(merges)
    writer.add_bos_token_id(200000)
    writer.add_eos_token_id(200001)
    writer.add_pad_token_id(200018)
    writer.add_add_bos_token(True)
    writer.add_add_sep_token(False)
    writer.add_chat_template((directory / "chat_template.jinja").read_text())
    writer.add_eot_token_id(200008)


def header(dest, directory=WORK):
    cfg = json.loads((directory / "config.json").read_bytes())["text_config"]
    gen = json.loads((directory / "generation_config.json").read_bytes())
    writer = gguf.GGUFWriter(dest, "muse-glimmer")
    writer.add_type("model")
    writer.add_sampling_top_k(gen["top_k"])
    writer.add_sampling_top_p(gen["top_p"])
    writer.add_sampling_temp(gen["temperature"])
    writer.add_name(f"{LABEL} Q4_K_M")
    writer.add_size_label("28B")
    writer.add_license("other")
    writer.add_license_name("No Anthropic License v1.0")
    writer.add_license_link(f"{BASE}/blob/{REV}/LICENSE-NAL.txt")
    writer.add_description(
        CREDIT
        + " Ternary projections expanded, rotated back and requantized. Text only."
    )
    writer.add_quantized_by("Which GGUF? (paulccg)")
    writer.add_source_url(f"{BASE}/tree/{REV}")
    writer.add_repo_url("https://github.com/paul-cch/which-gguf")
    writer.add_base_model_count(1)
    writer.add_base_model_name(0, LABEL)
    writer.add_base_model_repo_url(0, BASE)
    writer.add_block_count(cfg["num_hidden_layers"])
    writer.add_context_length(cfg["max_position_embeddings"])
    writer.add_embedding_length(cfg["hidden_size"])
    writer.add_feed_forward_length(cfg["intermediate_size"])
    writer.add_head_count(cfg["num_attention_heads"])
    writer.add_head_count_kv(cfg["num_key_value_heads"])
    writer.add_rope_freq_base(cfg["rope_parameters"]["rope_theta"])
    writer.add_layer_norm_rms_eps(cfg["rms_norm_eps"])
    writer.add_key_length(cfg["head_dim"])
    writer.add_value_length(cfg["head_dim"])
    writer.add_final_logit_softcapping(cfg["final_logit_softcapping"])
    writer.add_logit_scale(cfg["output_multiplier"])
    writer.add_sliding_window(cfg["sliding_window"])
    writer.add_sliding_window_pattern(
        [x == "sliding_attention" for x in cfg["layer_types"]]
    )
    vocabulary(writer, directory)
    writer.add_quantization_version(gguf.GGML_QUANT_VERSION)
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_Q4_K_M)
    for t in tensors():
        writer.add_tensor_info(t.dst, t.shape, np.float32, t.nbytes, raw_dtype=t.fmt)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    writer.close()
    with dest.open("ab") as stream:
        stream.write(bytes(-stream.tell() % 32))
