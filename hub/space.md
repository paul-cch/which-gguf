---
title: Which GGUF? RAM, VRAM and context calculator
emoji: 💾
colorFrom: green
colorTo: blue
sdk: static
app_file: index.html
license: mit
pinned: true
short_description: GGUF calculator for RAM, Mac, GPU and context length
thumbnail: https://huggingface.co/spaces/paulccg/which-gguf/resolve/main/cover.png
tags:
  - gguf
  - gguf-calculator
  - apple-silicon
  - metal
  - unified-memory
  - context-length
  - coding-agents
  - tool-calling
  - chat-template
  - benchmarks
  - llama-bench
  - llama-cpp
  - local-llm
  - quantization
  - kv-cache
  - multi-token-prediction
  - speculative-decoding
  - vram
  - mixture-of-experts
  - gpu-offload
  - memory-calculator
  - webassembly
  - mmproj
  - image-text-to-text
  - engram
datasets:
  - paulccg/which-gguf
  - paulccg/llama-bench-pairs
models:
  - Nanbeige/Nanbeige4.3-3B-GGUF
  - FermionResearch/Neutrino-2
  - paulccg/Neutrino-2-GGUF
  - paulccg/Neutrino-2-Trellis
  - paulccg/DeepSeek-V4.1-Flash-1214-Engram-PTQ1_0-GGUF
  - unsloth/DeepSeek-V4.1-Flash-1214-GGUF
  - ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF
  - AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF
  - AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF
  - magnitudedev/DeepSeek-V4.1-Flash-1214-GGUF
  - Qwen/Qwen3.5-4B
  - unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF
  - nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16
  - nvidia/Nemotron-Labs-Cascade-3-30B-A3B
  - bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF
  - LoyalAI/Pack-of-Pups
  - paulccg/Pack-of-Pups-IQ2_XS-GGUF
  - LoyalAI/loyal-6gb
  - paulccg/Loyal-6GB-TQ1_0-GGUF
  - paulccg/Loyal-6GB-MTP-GGUF
  - ggml-org/Qwen3.8-27B-GGUF
  - ggml-org/Qwen3.5-0.8B-GGUF
  - ggml-org/gemma-4-E2B-it-GGUF
  - unsloth/Qwen3.8-Flash-Next-GGUF
  - LoyalAI/Loyal-Puli-1.5-30B
  - paulccg/Loyal-Puli-1.5-30B-GGUF
  - LoyalAI/Loyal-Puli-30B
  - paulccg/Loyal-Puli-30B-AVX2
  - paulccg/Loyal-Puli-30B-GGUF
  - bartowski/SmolLM2-360M-Instruct-GGUF
  - unsloth/Qwen3.5-9B-GGUF
  - unsloth/Qwen3-4B-Instruct-2507-GGUF
  - unsloth/Qwen3.5-4B-GGUF
  - meta-models/Muse-Glimmer-1.5-30B-GGUF
  - paulccg/Muse-Glimmer-1.5-30B-mmproj-GGUF
  - bartowski/Muse-Glimmer-1.5-30B-GGUF
  - AtomicChat/Muse-Glimmer-1.5-30B-GGUF
  - magnitudedev/Muse-Glimmer-1.5-30B-GGUF
  - verycoololiver/Muse-Glimmer-1.5-30B-8GB-GGUF
  - unsloth/Muse-Glimmer-1.5-30B-GGUF
  - unsloth/Qwen4-35B-A3B-GGUF
  - AtomicChat/Qwen4-35B-A3B-GGUF
  - QUASAR-QAT/Qwen4-35B-A3B-GGUF
  - Xylolabs/Qwen4-35B-A3B-GGUF
  - ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF
  - magnitudedev/Qwen4-35B-A3B-GGUF
  - ggml-org/Qwen4-35B-A3B-GGUF
  - paulccg/Qwen4-35B-A3B-Engram-GGUF
  - qmint-ai/Qwen4-35B-A3B-GGUF
  - paulccg/Qwen4-35B-A3B-mmproj-GGUF
  - lmstudio-community/Qwen4-35B-A3B-GGUF
  - bartowski/Qwen4-35B-A3B-GGUF
  - unsloth/gpt-oss-120b-GGUF
  - unsloth/Inkling-2-Mini-GGUF
  - bartowski/granite-3.0-1b-a400m-instruct-GGUF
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

**Will this model fit on my computer?** [Open the picker](https://paulccg-which-gguf.static.hf.space/index.html), set your memory and context length, then search 2,185 GGUF builds or paste a Hugging Face model link. Select a cell to see the files, free memory and llama.cpp command.

[Check a file](https://paulccg-which-gguf.static.hf.space/inspect.html) · [Check a Mac](https://paulccg-which-gguf.static.hf.space/mac/index.html) · [Split RAM and VRAM](https://paulccg-which-gguf.static.hf.space/moe/index.html) · [Try the offline kit](https://github.com/paul-cch/which-gguf/releases/download/v1.11.0/which-gguf-offline.zip)

**Paste a file or a llama.cpp argument.** Try `-hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M` in the search box. Both parts together take 35.18 GB on disk. Choose **File sizes and hashes** to check 23,926 paths across 1,124 repositories. The [saved list](https://github.com/paul-cch/which-gguf/blob/v1.11.0/GUIDE.md#paste-a-file-or-a-command) also covers files without a RAM estimate.

**Writing a model card?** [Make a memory table](https://paulccg-which-gguf.static.hf.space/#repo=unsloth/Qwen3.5-4B-GGUF&quant=Q4_K_M&ctx=32768&kv=f16&card=repo) for a single build, a comparison or the whole indexed repository. Each row links to the revision we checked. To use your own model, select it in the picker and choose **Share → Model card**.

## How long a chat fits in RAM?

[Check one GGUF at up to eight context sizes](https://paulccg-which-gguf.static.hf.space/quick/index.html). With 13 GiB available, the Qwen3 4B Q4_K_M example fits 64K with an F16 cache, 128K with Q8 and 256K with Q4. Those are the largest listed CPU plans within budget. They do not measure how well the model uses that context.

Paste a public link or filename to check another build. [Download the offline HTML file](https://github.com/paul-cch/which-gguf/releases/download/gguf-quick-v1.1.0/gguf-quick.html) or [add the Chromium popup](https://github.com/paul-cch/which-gguf/tree/gguf-quick-v1.1.0/tools/quick#browser-popup) to check links on a model page. Select **Share** to save a PNG, copy Markdown for a model card or embed the calculator on your site.

## Compare CPU memory and answers

A 16 GiB laptop with 3 GiB kept free has **13 GiB** for the model. These two four-bit downloads look similar. At 128K, only the larger file fits with the default F16 cache.

| Unsloth Q4_K_M | Disk | 8K · F16 | 128K · F16 | 128K · Q8 |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-4B-Instruct-2507 | 2.33 | 3.53 | 20.43 | 12.00 |
| Qwen3.5-4B | 2.55 | 2.97 | 6.75 | 4.87 |

All sizes are in GiB. [Compare both builds](https://paulccg-which-gguf.static.hf.space/#repo=unsloth/Qwen3-4B-Instruct-2507-GGUF&quant=Q4_K_M&ctx=131072&memory=16&reserve=3&kv=f16&device=cpu&pin=unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M&pin=unsloth/Qwen3.5-4B-GGUF:Q4_K_M) and change the cache. Q8 brings both CPU plans within budget. A smaller cache can change the output. [Try one sentence locally](https://huggingface.co/spaces/paulccg/kv-cache-lab) or [compare Q8 keys with Q8 values on 14 GGUF builds](https://paulccg-which-gguf.static.hf.space/kv-choices/index.html#model=mixed-qwen4&cache=pair).

## Before downloading

1. Set aside memory for your OS, other apps and runtime overhead. Allow space in the context window for the reply.
2. Select **Compare** to keep up to four files side by side. Open **Files & details** to copy a command pinned to the original revision.
3. [Save the **Will it fit?** bookmark](https://paul-cch.github.io/which-gguf/#shortcut) on a desktop browser. It opens a public Hub model in the picker with your settings. Use **Share** to copy a comparison link or save a chart.

The main grid estimates text buffers. CPU mode uses Linux x86-64 plans. Mac mode uses Apple M3 Metal plans. GPU mode checks whether the CPU estimate fits in VRAM alone. A file over that budget can still work with partial offload. [Check your own GPU](https://paulccg-which-gguf.static.hf.space/device/index.html) or [compare 74 coding builds](https://paulccg-which-gguf.static.hf.space/coding-models/split/index.html) on software Vulkan. Actual peak memory varies.

**Need more room in VRAM?** At 32K with an F16 cache, [Nanbeige 4.3 3B Q8_0](https://paulccg-which-gguf.static.hf.space/coding-models/split/index.html#pick=Nanbeige/Nanbeige4.3-3B-GGUF:Q8_0&all=1&ctx=32768&kv=f16&place=all&vram=8&memory=16) used 8.65 GiB of planned VRAM and 1.09 GiB of RAM. [Moving KV to RAM](https://paulccg-which-gguf.static.hf.space/coding-models/split/index.html#pick=Nanbeige/Nanbeige4.3-3B-GGUF:Q8_0&all=1&ctx=32768&kv=f16&place=all&vram=8&memory=16&kvram=1) changed that to 3.26 and 6.59 GiB. This puts attention on the CPU too. [Test the allocation on your own GPU](https://github.com/paul-cch/which-gguf/tree/coding-fit-v1.2.0/tools/coding_gpu#check-your-own-gpu) before downloading the weights.

## Check a file on your GPU

**Can Glimmer 30B fit on a 4 GiB GPU?** [Try 27 and 28 layers](https://paulccg-which-gguf.static.hf.space/glimmer-8gb/index.html) with [verycoololiver’s 8.05 GB GGUF](https://huggingface.co/verycoololiver/Muse-Glimmer-1.5-30B-8GB-GGUF). At 8K with a Q4_0 cache, our software Vulkan plans used 3,502 and 3,623 MiB on the GPU. Keeping 512 MiB free leaves a 3,584 MiB budget. [Check your own card](https://github.com/paul-cch/which-gguf/tree/glimmer-split-v1.0.0/tools/glimmer/split) or [save the calculator offline](https://github.com/paul-cch/which-gguf/releases/download/glimmer-split-v1.0.0/glimmer-split.html).

**How many layers fit in 6 GiB?** [Try 26 and 27 layers](https://paulccg-which-gguf.static.hf.space/device/index.html#pick) with Unsloth’s 13.12 GB Glimmer. Our software Vulkan plan went from 6,100 to 6,306 MiB and crossed the budget. Choose **Pick GPU layers** to get a check for your own machine.

With [hf gguf 1.11](https://github.com/paul-cch/hf-gguf#install) and `llama-fit-params` installed, set the usable RAM and VRAM in GiB. You get a suggested split, filenames and server command. The tool leaves the weights on the Hub.

```sh
hf gguf fit unsloth/Muse-Glimmer-1.5-30B-GGUF --quant UD-IQ3_XXS -c 32k --kv q8_0/q4_0 --ram 12 --vram 6
```

### Which Loyal Puli Q4 fits a 12 GiB card?

[Compare the 16.94 GB and 19.25 GB files](https://paulccg-which-gguf.static.hf.space/loyal-puli-1-5/split/index.html). They share a filename. With 11 GiB of usable VRAM and 13 GiB of usable RAM at 32K, the software Vulkan plans allowed 39 and 36 requested layers respectively. [Check your own GPU](https://paulccg-which-gguf.static.hf.space/loyal-puli-1-5/split/index.html#local) with the [96 KB offline checker](https://github.com/paul-cch/which-gguf/releases/download/puli-split-v1.0.0/puli-fit.pyz) before downloading either file.

### Check a public file link

[Start with Muse Glimmer 1.5 30B](https://paulccg-which-gguf.static.hf.space/inspect.html#url=https://huggingface.co/magnitudedev/Muse-Glimmer-1.5-30B-GGUF/blob/a0b873f58bfa56735dbf948ca50f84178e1c7754/IQ3_XXS/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf&ctx=32768&kv=q8_0%3Aq4_0) or paste another public GGUF link. Choose **Find files**, **Check memory** and **Check GPU split**. Run the command on a machine with `llama-fit-params` and [open the report locally](https://paulccg-which-gguf.static.hf.space/device/index.html). The viewer checks both RAM and VRAM.

For that 11.29 GB file, the [Python tool](https://github.com/paul-cch/which-gguf/releases/download/v1.11.0/which-gguf-device.pyz) read 13.17 MB of GGUF data. The 26-layer plan used 4,687 MiB on software Vulkan and 6,479 MiB of system RAM. A physical GPU can allocate differently. [Setup, limits and 432 comparisons with full files](https://github.com/paul-cch/which-gguf/tree/v1.11.0/tools/fit)

### Can Nanbeige 4.3 3B fit on a 4 GiB card?

[Compare the four official files](https://paulccg-which-gguf.static.hf.space/nanbeige/index.html) or [check your own GPU](https://paulccg-which-gguf.static.hf.space/nanbeige/index.html#local). At 24K, the Q4_K_M file planned 6,115 MiB of device memory with F16 cache, 4,138 with Q8_0 and 3,478 with Q5_1. That last setting leaves 618 MiB on a 4 GiB device. Our software Vulkan build kept the output matrix in RAM. Your GPU might also need space for that matrix and for runtime overhead.

## Check the download

- [Open a GGUF on your device](https://paulccg-which-gguf.static.hf.space/inspect.html) or choose a public link. Local files stay on your machine. The inspector asks before reading a remote file prefix.
- [Compare the tensors in two builds](https://paulccg-which-gguf.static.hf.space/gguf-diff/index.html) or [find shards you can reuse](https://paul-cch.github.io/which-gguf/identify/#reuse).
- [Find the longest context that fits](https://paulccg-which-gguf.static.hf.space/context-length/index.html), [budget for images](https://paulccg-which-gguf.static.hf.space/vision.html) or [find a matching draft model](https://paulccg-which-gguf.static.hf.space/mtp/index.html).

With a recent [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli), try the [community extension](https://github.com/paul-cch/hf-gguf). This example downloads the small index and prints the 12.00 GiB plan. You decide whether to run the model download command.

```sh
hf extensions install paul-cch/hf-gguf
hf gguf unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M -m 16 --reserve 3 -c 128K --kv q8_0
```

## Run a specific model

| Question | Worked example |
| --- | --- |
| Can I use an 8 GiB GPU? | [Inkling 2 Mini with experts in RAM](https://paulccg-which-gguf.static.hf.space/device/index.html#inkling) · [Replay a 4 GiB cache](https://paulccg-which-gguf.static.hf.space/moe/replay/index.html#trace=inkling-map) |
| Why did `-np 4` cut my context to 2K? | [Plan context per chat](https://paulccg-which-gguf.static.hf.space/context-length/slots/index.html) · [Read a startup log](https://paulccg-which-gguf.static.hf.space/context-length/slots/index.html#log) · [Four prompts in a shared cache](https://paulccg-which-gguf.static.hf.space/context-length/slots/index.html#busy) |
| What did `--moe-cache-fit` choose? | [Read a server log](https://paulccg-which-gguf.static.hf.space/moe/auto/index.html) · [Preview 614 builds before downloading](https://paulccg-which-gguf.static.hf.space/moe/auto/index.html#preview) |
| What changes if I compress vision? | [100 charts with three Muse Glimmer encoders](https://paulccg-which-gguf.static.hf.space/muse-glimmer/index.html?a=q8&b=bf16#answers) |
| How do I stop repeated tool calls? | [Check a saved history locally](https://paulccg-which-gguf.static.hf.space/tool-calls/loops/index.html) · [Pause repeats in Pi](https://paulccg-which-gguf.static.hf.space/tool-calls/loops/index.html#guard) · [Compare 20 chat templates](https://paulccg-which-gguf.static.hf.space/tool-calls/loops/index.html#templates) |
| Can I run Neutrino-2 on CPU? | [5.23 GB Trellis and 18.65 GB Q5_0](https://paulccg-which-gguf.static.hf.space/neutrino-cpu/index.html) · [Image input with Inkling Q8_0](https://paulccg-which-gguf.static.hf.space/neutrino-cpu/vision/index.html) |
| Can Puli find three codes in a million tokens? | [One A100 run per length and a test kit](https://paulccg-which-gguf.static.hf.space/recall/index.html) |
| How much speed does CPU offload cost? | [Qwen4 on RTX 5090](https://paulccg-which-gguf.static.hf.space/llama-bench/results/index.html#k199.k200) · [Q8 vs F16 on M5 Ultra](https://paulccg-which-gguf.static.hf.space/llama-bench/results/index.html#matrix) · [1,661 pairs on 18 hardware setups](https://huggingface.co/datasets/paulccg/llama-bench-pairs) |
| Will the model slow down as my chat grows? | [SmolLM2 at three starting depths](https://paulccg-which-gguf.static.hf.space/llama-bench/index.html) · [Read a local KV log](https://paulccg-which-gguf.static.hf.space/coding-models/cache/index.html) |

Powered by Neutrino, Fermion Research. Powered by Loyal Puli 1.5 by [Loyal](https://loyal.ai).

[Find more tools](https://paul-cch.github.io/which-gguf/#guides) · [Browse 51 tables](https://paulccg-which-gguf.static.hf.space/data/index.html) · [Get the dataset](https://huggingface.co/datasets/paulccg/which-gguf) · [Read the full guide](https://github.com/paul-cch/which-gguf/blob/main/GUIDE.md) · [Source and issues](https://github.com/paul-cch/which-gguf)

The picker reads a public index. Your searches and settings stay in your tab unless you share them. The 23 December snapshot contains 46,032 CPU plans and 46,032 Apple M3 plans. [See the method and six CPU checks](https://github.com/paul-cch/which-gguf/blob/main/GUIDE.md#method).

Code is MIT licensed. The original memory index is CC0. The [speed comparisons and original measurements](https://huggingface.co/datasets/paulccg/llama-bench-pairs#credit-and-reuse) use CC BY 4.0. Inter and IBM Plex Mono use the SIL Open Font License. Model terms remain with the original publishers.
