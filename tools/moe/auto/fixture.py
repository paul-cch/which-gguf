"""Write a small artificial MoE graph, for server initialization and memory checks only."""

import sys
from pathlib import Path

src = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(src / "gguf-py"))
import gguf
import numpy as np

path = Path(sys.argv[2])
if path.exists() or path.is_symlink():
    raise SystemExit("Use a new fixture path.")
g = gguf.GGUFWriter(path, "qwen3moe")
D, V, E, L, F = 256, 512, 16, 3, 512
g.add_name("Allocation test only, synthetic zero weights")
g.add_context_length(8192)
g.add_embedding_length(D)
g.add_vocab_size(V)
g.add_block_count(L)
g.add_feed_forward_length(2 * F)
g.add_expert_count(E)
g.add_expert_used_count(2)
g.add_expert_feed_forward_length(F)
g.add_head_count(4)
g.add_head_count_kv(2)
g.add_key_length(64)
g.add_value_length(64)
g.add_rope_dimension_count(64)
g.add_layer_norm_rms_eps(1e-6)
g.add_tokenizer_model("llama")
g.add_token_list(
    [
        "<unk>",
        "<s>",
        "</s>",
        *[f"<0x{i:02X}>" for i in range(256)],
        *[f"num{i}" for i in range(259, V)],
    ]
)
g.add_token_types([2, 3, 3, *([6] * 256), *([1] * (V - 259))])
g.add_token_scores([-1.0] * V)
g.add_bos_token_id(1)
g.add_eos_token_id(2)


def weight(name, *dims):
    g.add_tensor(
        name + ".weight",
        np.zeros(
            dims[::-1],
            dtype=np.float32
            if len(dims) == 1 or name.endswith("ffn_gate_inp")
            else np.float16,
        ),
    )


weight("token_embd", D, V)
weight("output_norm", D)
weight("output", D, V)
for i in range(L):
    pre = f"blk.{i}."
    for name, shape in {
        "attn_norm": (D,),
        "attn_q": (D, D),
        "attn_k": (D, 128),
        "attn_v": (D, 128),
        "attn_output": (D, D),
        "attn_k_norm": (64,),
        "attn_q_norm": (64,),
        "ffn_norm": (D,),
        "ffn_gate_inp": (D, E),
        "ffn_gate_exps": (D, F, E),
        "ffn_up_exps": (D, F, E),
        "ffn_down_exps": (F, D, E),
    }.items():
        weight(pre + name, *shape)
g.write_header_to_file()
g.write_kv_data_to_file()
g.write_tensors_to_file()
g.close()
print("Synthetic shape with three layers and 16 routed experts", path.stat().st_size)
