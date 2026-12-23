---
title: llama.cpp VRAM calculator and log viewer
emoji: 🧮
colorFrom: green
colorTo: yellow
sdk: static
app_file: index.html
license: mit
short_description: Check GPU offload and RAM before downloading GGUF weights
thumbnail: https://huggingface.co/spaces/paulccg/llama-cpp-gguf-vram-calculator/resolve/main/cover.png
tags:
  - llama-cpp
  - gguf
  - vram
  - memory-calculator
  - kv-cache
  - gpu-offload
  - local-llm
datasets:
  - paulccg/which-gguf
models:
  - Qwen/Qwen2.5-1.5B-Instruct-GGUF
  - unsloth/Qwen3.5-9B-GGUF
  - LiquidAI/LFM2.5-350M-GGUF
---

# Where does the memory go?

Find out how much llama.cpp puts in system RAM and how much goes to each GPU. Compare different numbers of offloaded layers or add up allocations on a shared-memory machine.

1. **If you have a log**, paste the table starting with `memory breakdown [MiB]` and include all its rows. The viewer also reads `fit_memory_breakdown` JSON events. It processes the text in your tab and exports just the memory figures, layer settings and standard buffer names.
2. **If you’re choosing a file**, select **Plan a GGUF**. The command uses your own `llama-fit-params` and a small set of sizing templates. It needs no model weights. Paste the resulting JSON into **Read a log**.
3. **If you want to try an example**, change the GPU layer count and watch the two bars move. This example used a software Vulkan driver. Switch to **CPU example** to see a buffer that’s easy to miss.

## Why count CPU_REPACK?

For [Qwen2.5 1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) at 16K with an F16 cache and Q4_K_M weights, the Host row reports 994 MiB. A separate CPU_REPACK row holds 596 MiB of weights. Together the rows add up to 1,590 MiB.

Across [2,185 GGUF builds](https://huggingface.co/datasets/paulccg/which-gguf/blob/main/verification/fit-print.csv), 597 had a CPU_REPACK buffer of at least 1 GiB on the Linux x86-64 machine used for these checks. Repacking depends on the processor and build. Logical allocations can differ from peak resident memory.

## Run locally

Install a recent [llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/b13638) with `llama-fit-params` and `--log-jsonl`. Download the [offline helper](https://github.com/paul-cch/which-gguf/releases/download/v1.3.0/which-gguf-device.pyz) and run it with Python 3.10+.

```sh
python3 which-gguf-device.pyz unsloth/Qwen3.5-9B-GGUF --quant Q4_K_M --context 32k --gpu-layers 0,8,16,all --offline --json
```

The templates describe the tensor shapes, storage types and offsets of the indexed builds. The helper creates temporary sparse files, calls the local planner in offline mode and removes the files. Use a temporary drive that supports sparse files. The helper also accepts a local GGUF with `--file`. Neither check runs inference.

[Offline viewer](https://github.com/paul-cch/which-gguf/releases/latest/download/llama-memory.html) · [Pick a GGUF for your RAM budget](https://huggingface.co/spaces/paulccg/which-gguf) · [Source and validation](https://github.com/paul-cch/which-gguf#device-check) · [Report a mismatch](https://github.com/paul-cch/which-gguf/issues/new)

Part of Which GGUF? Code is MIT licensed. The original measurements are CC0. The embedded Inter and IBM Plex Mono fonts use the SIL Open Font License.
