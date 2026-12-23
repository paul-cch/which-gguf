---
pretty_name: "Which GGUF? Local LLM memory plans"
license: cc0-1.0
size_categories:
  - 10K<n<100K
tags:
  - gguf
  - llama-cpp
  - local-llm
  - quantization
  - kv-cache
  - inference
  - vram
  - memory
configs:
  - config_name: default
    data_files:
      - split: train
        path: data/gguf.parquet
---

# Which GGUF?

**Which model file fits in memory at the context length you need?** Look up 46,032 llama.cpp CPU memory plans for 2,185 GGUF builds. Each row links a real file or shard set to a context length and cache type.

[Try the interactive picker](https://huggingface.co/spaces/paulccg/which-gguf) · [Check a GGUF outside this dataset](https://paulccg-which-gguf.static.hf.space/inspect.html) · [Download Parquet](https://huggingface.co/datasets/paulccg/which-gguf/resolve/main/data/gguf.parquet) · [Source and reproduction](https://github.com/paul-cch/which-gguf)

## The smaller download can need more RAM

Both files below have about four billion parameters and use `Q4_K_M` weights. At 128K, the first model reserves 18 GiB for context alone. The second reserves 4.05 GiB.

| GGUF release | On disk | 8K | 32K | 128K |
|---|---:|---:|---:|---:|
| [Qwen3-4B-Instruct-2507](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/tree/a06e946bb6b655725eafa393f4a9745d460374c9) | 2.33 | 3.53 | 6.91 | 20.43 |
| [Qwen3.5-4B](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/tree/e87f176479d0855a907a41277aca2f8ee7a09523) | 2.55 | 2.97 | 3.72 | 6.75 |

All sizes are in GiB. Token counts use multiples of 1,024. The three context columns include weights, state and compute buffers with an F16 cache. [Change the context and cache yourself](https://paulccg-which-gguf.static.hf.space/#repo=unsloth/Qwen3-4B-Instruct-2507-GGUF&quant=Q4_K_M&ctx=131072&memory=16&reserve=3&kv=f16&device=cpu&pin=unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M&pin=unsloth/Qwen3.5-4B-GGUF:Q4_K_M).

## Q8 KV cache or Q3 weights?

Starting with Q4_K_M weights and an F16 cache, changing the cache to Q8_0 saved more RAM than using a Q3_K_M file in 7 of 56 model pairs at 8K tokens. At 128K it saved more in 42 of the same 56 pairs. Each pair uses one publisher and one revision. These figures compare planned CPU memory. They do not measure quality or speed.

[Explore the matched models](https://paul-cch.github.io/which-gguf/cache-vs-weights/) · [Get the 392 comparisons as CSV](https://paul-cch.github.io/which-gguf/cache-vs-weights/pairs.csv) · [Reproduce the analysis](https://github.com/paul-cch/which-gguf/blob/main/tools/compare_cache.py)

## Find four-bit files for a 16 GiB laptop

This query keeps 3 GiB free and asks for a 32K context. The single split is named `train` for compatibility with the datasets library. It contains a lookup table.

```python
from datasets import load_dataset

plans = load_dataset("paulccg/which-gguf", split="train")
fits = plans.filter(
    lambda r: r["quant"] == "Q4_K_M"
    and r["kv_type"] == "f16"
    and r["context_tokens"] == 32768
    and r["total_bytes"] <= 13 * 2**30
)
for row in fits.sort("total_bytes").select(range(5)):
    print(row["repo_id"], row["filename"], row["total_gib"])
```

For the December release, use `revision="v1.0.0"`. The [compact JSON index](https://huggingface.co/datasets/paulccg/which-gguf/resolve/v1.0.0/catalog.json) supplies the browser app and CLI.

## What one row means

| Columns | Interpretation |
|---|---|
| `model`, `repo_id`, `revision`, `quant` | Display name, publisher’s GGUF repository, pinned commit and filename label. Different publishers can package the same model differently. |
| `filename`, `files`, `shard_count`, `file_bytes` | First file, complete ordered list of paths with byte sizes and publisher SHA-256 values, number of parts and total download bytes. |
| `context_tokens`, `kv_type` | Requested window and cache setting for both K and V. Values are `f16`, `q8_0` or `q4_0`. Some architectures use other state internally. |
| `model_bytes`, `context_bytes`, `compute_bytes` | Planned model buffers, context state including recurrent state, and temporary computation buffers. |
| `total_bytes`, `total_gib` | Sum of the three buffers, and that sum divided by 2³⁰ rounded to four decimals. Use bytes for boundary checks. |
| `lazy_bytes`, `repacked_bytes` | Portions of the model total associated with on-demand reads and CPU repacking. Adding these again would double-count them. |
| `base_model`, `license_tag` | Upstream tags when available. Check the original terms before using weights. |
| `architecture`, `parameter_count`, `layer_count`, `context_limit` | Metadata reported by llama.cpp. A parameter count may include tensors outside the active path. |
| `backend`, `n_batch`, `n_ubatch`, `n_seq_max`, `flash_attention`, `swa_full`, `llama_cpp`, `snapshot` | Backend, planner settings, engine commit and snapshot date. |

## How the table was made

The 23 December 2026 snapshot covers 115 model names, 157 public GGUF repositories, 72 quantization labels and 199 multi-file builds. Selection favours popular releases and smaller models that run on laptops. The sample is curated. It does not cover the whole Hub.

The collector reads bounded prefixes at pinned revisions, checks tensor extents against published file lengths, then builds temporary sparse files with the original metadata. It calls [llama.cpp at 5c9cd37](https://github.com/ggml-org/llama.cpp/tree/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098) with `no_alloc` on Linux x86-64. Identical sets of SHA-256 values reuse the same result. It sums all buffer types, including CPU repacking. The [exclusion log](https://github.com/paul-cch/which-gguf/blob/main/data/exclusions.tsv) explains rejected builds.

Each plan uses one text sequence, Flash Attention, 512 batch tokens and 128 microbatch tokens. Windows double from 2K to 256K and stop at the model’s declared limit. Unsupported combinations have no row. The table excludes vision projectors, draft models and adapters.

## What the estimates can tell you

In [six checks with full weights](https://github.com/paul-cch/which-gguf/blob/main/data/runtime-checks.json), the three planned buffer sizes matched the loaded buffers byte for byte. Those checks cover small CPU models. The separate CLI runs reached peak resident memory from 33 MiB below to 473 MiB above the planned totals. Keep room for the runtime, operating system and other applications.

These are CPU allocation estimates. GPU offloading, Metal, CUDA, runtime versions and paging can all change what fits. This table measures neither speed nor output quality.

## Reuse

Original numerical results and the compiled index are [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The [code](https://github.com/paul-cch/which-gguf) is MIT licensed. Each model retains its own terms. No weights or tokenizer data are distributed here.
