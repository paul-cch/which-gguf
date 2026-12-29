# Which GGUF?

**Check whether a local LLM fits your RAM or VRAM at real context lengths (32K–128K) *before* downloading multi-GB weights.** Runs 100% locally in your browser or CLI — zero accounts, zero telemetry, offline-ready.

**[Open the calculator (HF Space)](https://huggingface.co/spaces/paulccg/which-gguf)** · **[64K KV-Cache Study (2,700 evals)](https://paul-cch.github.io/which-gguf/kv-long/)** · **[Inspect any GGUF URL](https://paulccg-which-gguf.static.hf.space/inspect.html)** · **[Offline kit (zero network)](https://github.com/paul-cch/which-gguf/releases/download/v1.11.0/which-gguf-offline.zip)**

[![Qwen3-4B-Instruct-2507 is 2.33 GiB on disk and needs 20.43 GiB of planned CPU memory at 128K. Qwen3.5-4B is 2.55 GiB on disk and needs 6.75 GiB. Both use Q4_K_M weights and an F16 cache.](media/cover.png)](https://paulccg-which-gguf.static.hf.space/#repo=unsloth/Qwen3-4B-Instruct-2507-GGUF&quant=Q4_K_M&ctx=131072&memory=16&reserve=3&kv=f16&device=cpu&pin=unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M&pin=unsloth/Qwen3.5-4B-GGUF:Q4_K_M)

## Why file size isn't enough

On a **16 GiB laptop** (leaving 3 GiB for the OS), both 4B Q4_K_M files above fit easily at 8K context. At **128K context**:

- **Qwen3-4B-Instruct-2507** (2.33 GiB on disk) plans **20.43 GiB** of memory—18 GiB is just the F16 KV cache.
- **Qwen3.5-4B** (2.55 GiB on disk) plans **6.75 GiB** (4.05 GiB for cache).

Switching Qwen3's KV cache from `f16` to `q8_0` drops its plan from **20.43 GiB to 12.00 GiB**, fitting the 13 GiB budget. [Open this comparison live](https://paulccg-which-gguf.static.hf.space/#repo=unsloth/Qwen3-4B-Instruct-2507-GGUF&quant=Q4_K_M&ctx=131072&memory=16&reserve=3&kv=f16&device=cpu&pin=unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M&pin=unsloth/Qwen3.5-4B-GGUF:Q4_K_M).

## Does quantizing the KV cache actually hurt at 64K?

We ran **[2,700 paired long-context evaluations](https://paul-cch.github.io/which-gguf/kv-long/)** across four flagship architectures (`Qwen4-35B-A3B`, `Qwen3.8-27B`, `Gemma-4-26B-A4B`, and `Qwen3-Coder-30B-A3B`) at 8K–64K on `llama.cpp b13721` (CUDA Flash Attention):

- **`Q8 / Q8` is lossless** across all four models at 64K (91.1% vs. 91.7% F16 pooled, `n=180`, McNemar `p=1.00`).
- **On pure full-attention GQA (`Qwen3-Coder-30B-A3B`), Keys matter far more than Values:** `-ctk q8_0 -ctv q4_0` saved 3.48 GiB with zero drop (82.2%), while `-ctk q4_0 -ctv q8_0` dropped to 64.4% at the exact same VRAM (8–0 paired flips, `p=0.0078`).
- **On sliding-window (`Gemma-4-26B`), `Q4` KV is a trap:** it saves only 0.91 GiB at 64K while losing −13.3 pp (`p=0.031`) and −34% decode speed.
- **Hidden CUDA speed tax:** `Q4 / Q4` cut 64K decode speed by **−74%** on `Qwen3-Coder` (`123 → 32 tok/s`) and **−42%** on `Qwen3.8-27B`. [Read the full report & raw data →](https://paul-cch.github.io/which-gguf/kv-long/)

## Use it from the command line

Install the [Hugging Face CLI extension](https://github.com/paul-cch/hf-gguf):

```sh
hf extensions install paul-cch/hf-gguf

# Check CPU/RAM fit for a build at 128K with Q8 KV cache (fetches index only, no weights)
hf gguf unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M -m 16 --reserve 3 -c 128K --kv q8_0

# Find the best GPU + RAM layer split for 6 GiB VRAM and 12 GiB RAM (uses llama-fit-params)
hf gguf fit unsloth/Muse-Glimmer-1.5-30B-GGUF --quant UD-IQ3_XXS -c 32k --kv q8_0/q4_0 --ram 12 --vram 6
```

Outside the precomputed index? Pass `--hub <repo>:<quant>` or paste a Hugging Face URL into the [browser inspector](https://paulccg-which-gguf.static.hf.space/inspect.html) to read only the GGUF header (a few MB instead of downloading multi-GB weights).

## How it works

- **2,185 builds** across 115 models with precomputed `llama.cpp` allocation plans (CPU, Apple M3, and GPU/RAM splits), plus size/hash metadata for **23,926 files across 1,124 repositories**.
- **Buffer estimates, not peak RSS:** figures reflect `llama.cpp` tensor and KV-cache plans. Leave headroom for OS and runtime overhead, and check your own backend with `llama-fit-params` or `hf gguf fit` when cutting it close.
- **No weights distributed:** the app links directly to upstream Hugging Face revisions and prints pinned download/server commands.

<details>
<summary>More calculators, research notes, and offline tools</summary>

- **GPU & partial offload:** [Pick GPU layers](https://paul-cch.github.io/which-gguf/device/#pick) · [Split MoE models (GPU + RAM)](https://paul-cch.github.io/which-gguf/moe/) · [Coding models by RAM/VRAM budget](https://paul-cch.github.io/which-gguf/coding-models/split/) · [Glimmer 30B on 4–8 GiB GPUs](https://paul-cch.github.io/which-gguf/glimmer-8gb/)
- **Server & context tools:** [Context per chat slot (`llama-server`)](https://paul-cch.github.io/which-gguf/context-length/slots/) · [Quick single-model table & Chromium popup](https://paul-cch.github.io/which-gguf/quick/) · [Will it fit? bookmarklet](https://paul-cch.github.io/which-gguf/#shortcut) · [Compare two GGUF builds](https://paul-cch.github.io/which-gguf/gguf-diff/)
- **Experiments & datasets:** [KV cache quantization vs. answer changes (14 builds × 1,267 questions)](https://paul-cch.github.io/which-gguf/kv-choices/) · [1,661 `llama-bench` pairs](https://paul-cch.github.io/which-gguf/llama-bench/results/) · [Puli 1.5 1M-token retrieval check](https://paul-cch.github.io/which-gguf/recall/) · [Vision projector quantization (BF16 vs Q8)](https://paul-cch.github.io/which-gguf/muse-glimmer/) · [MoE expert cache replay](https://paul-cch.github.io/which-gguf/moe/replay/)
- **Data & offline bundles:** [Browse 51 tables + DuckDB SQL](https://paul-cch.github.io/which-gguf/data/) · [Hugging Face Parquet dataset](https://huggingface.co/datasets/paulccg/which-gguf) · [Offline Python picker (`.pyz`)](https://github.com/paul-cch/which-gguf/releases/download/v1.11.0/which-gguf.pyz) · [Offline MCP server & agent skill](GUIDE.md#offline-mcp-server)
- **Full documentation & reproduction:** [GUIDE.md](GUIDE.md) · [Search all tools and guides](https://paul-cch.github.io/which-gguf/#guides)

</details>

## Contributing & license

[Report a memory mismatch or suggest a model](https://github.com/paul-cch/which-gguf/issues/new) (include the file link, context length, cache type, backend, and `llama.cpp` build).

Code is [MIT](LICENSE). The numerical index is [CC0](data/LICENSE.md). Speed comparisons are [CC BY 4.0](https://huggingface.co/datasets/paulccg/llama-bench-pairs#credit-and-reuse). Inter and IBM Plex Mono use the [SIL Open Font License](docs/fonts); see [engine notices](docs/engine-licenses.txt) for `llama.cpp`, Emscripten, and linked libraries.
