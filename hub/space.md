---
title: Which GGUF?
emoji: 💾
colorFrom: green
colorTo: blue
sdk: static
app_file: index.html
license: mit
pinned: true
short_description: Find local LLM files that fit your RAM, VRAM and context
thumbnail: https://huggingface.co/spaces/paulccg/which-gguf/resolve/main/cover.png
tags:
  - gguf
  - llama-cpp
  - local-llm
  - quantization
  - kv-cache
  - vram
  - memory-calculator
datasets:
  - paulccg/which-gguf
models:
  - unsloth/Qwen3.5-9B-GGUF
  - unsloth/Qwen3-4B-Instruct-2507-GGUF
  - unsloth/Qwen3.5-4B-GGUF
  - unsloth/Qwen4-35B-A3B-GGUF
  - unsloth/Qwen3.8-27B-GGUF
  - unsloth/gemma-4-12b-it-GGUF
  - unsloth/SmolLM2-135M-Instruct-GGUF
  - LiquidAI/LFM2.5-350M-GGUF
  - unsloth/gemma-3-270m-it-GGUF
  - unsloth/Qwen3.5-0.8B-GGUF
  - unsloth/Llama-3.2-1B-Instruct-GGUF
  - Qwen/Qwen2.5-1.5B-Instruct-GGUF
---

# Which GGUF?

Set your memory and context window. Search for a local model, choose a file and copy the llama.cpp command. You can compare four builds, change their cache settings together and share the result.

**Try the [two-model comparison](https://paulccg-which-gguf.static.hf.space/#repo=unsloth/Qwen3-4B-Instruct-2507-GGUF&quant=Q4_K_M&ctx=131072&memory=16&reserve=3&kv=f16&device=cpu&pin=unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M&pin=unsloth/Qwen3.5-4B-GGUF:Q4_K_M)**. Two four-bit files are close in size. At 128K tokens with an F16 cache, one needs 20.43 GiB and the other needs 6.75 GiB in planned CPU buffers.

**[Q8 cache or Q3 weights?](https://paul-cch.github.io/which-gguf/cache-vs-weights/)** Changing the cache saved more memory in 7 of 56 matched model pairs at 8K tokens and 42 at 128K. Check your model in the interactive guide.

## Before downloading

1. Set your memory pool and how much to keep free. Use the memory of one device.
2. Select a context window. Try **Fits 4-bit+** to hide models that only fit with more aggressive compression.
3. Pick a cell in the memory map. **Files & details** shows the exact files, hashes and a command pinned to the original revision.
4. Choose **Compare** to keep a build on screen. **Share** copies a link or saves an image.

The [dataset](https://huggingface.co/datasets/paulccg/which-gguf) contains 46,032 native llama.cpp CPU plans for 2,185 builds. The picker uses the real file sizes and accounts for split downloads. Its default example uses Qwen3.5-9B. Other useful cases include Qwen4-35B-A3B for multi-file downloads, Qwen3.8-27B for long contexts and Gemma 4 12B for sliding-window attention.

Mac and GPU estimates use the CPU plans as an approximation. Actual device allocations and peak process memory vary. This is a text-only planning tool. No inference runs when you visit the Space.

The browser reads a public, versioned data file. Searching and changing settings stay in your tab. There are no tracking scripts.

[Four examples for 16 GiB](https://huggingface.co/collections/paulccg/which-gguf-local-llms-on-16-gib-of-ram-6b2b12e2f4cc786c141c8023) · [Offline download](https://github.com/paul-cch/which-gguf/releases/latest/download/which-gguf.html) · [Source, CLI and six runtime checks](https://github.com/paul-cch/which-gguf) · [Report a mismatch](https://github.com/paul-cch/which-gguf/issues/new)

Code is MIT licensed. The original memory index is CC0. Inter and IBM Plex Mono use the SIL Open Font License. Model terms remain with the original publishers.
