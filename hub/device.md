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
  - mixture-of-experts
  - local-llm
datasets:
  - paulccg/which-gguf
models:
  - unsloth/Inkling-2-Mini-GGUF
  - Qwen/Qwen2.5-1.5B-Instruct-GGUF
  - unsloth/Qwen3.5-9B-GGUF
  - LiquidAI/LFM2.5-350M-GGUF
  - magnitudedev/Muse-Glimmer-1.5-30B-GGUF
  - unsloth/Muse-Glimmer-1.5-30B-GGUF
---

# Where does the memory go?

Find out how much llama.cpp puts in system RAM and how much goes to each GPU. Compare different numbers of offloaded layers or add up allocations on a shared-memory machine.

1. **If you have a log**, paste the table starting with `memory breakdown [MiB]` and include all its rows. The viewer also reads `fit_memory_breakdown` JSON events. It processes the text in your tab and exports just the memory figures, layer settings and standard buffer names.
2. **If you’re choosing a file**, select **Plan a GGUF**. The command uses your own `llama-fit-params` and a small set of sizing templates. It needs no model weights. Paste the resulting JSON into **Read a log**.
3. **If you want to try an example**, change the GPU layer count and watch the two bars move. This example used a software Vulkan driver. Switch to **CPU example** to see a buffer that’s easy to miss.

## How many GPU layers fit in 6 GiB?

[Try the Glimmer example](https://paulccg-which-gguf.static.hf.space/device/index.html#pick) or choose **Plan a GGUF → Pick GPU layers**. With 12 GiB of usable RAM and 6 GiB of usable VRAM, our Linux software Vulkan test picked 26 layers. Moving to 27 took the device from 6,100 to 6,306 MiB. The budget was 6,144 MiB.

Install [hf gguf](https://github.com/paul-cch/hf-gguf#install) and put `llama-fit-params` on your PATH to check the split on your machine.

```sh
hf gguf fit unsloth/Muse-Glimmer-1.5-30B-GGUF --quant UD-IQ3_XXS -c 32k --kv q8_0/q4_0 --ram 12 --vram 6
```

Use `--unified 12` instead of both budgets on a machine with one shared pool. For automatic limits use `--pick`. The tool prints commands when the tested settings fit. Only run them after checking free disk space and the model terms. [See the search and four server checks](https://github.com/paul-cch/which-gguf/tree/v1.11.0/tools/fit#pick-a-split).

## Can I check a model outside the menu?

[Open the file link](https://paulccg-which-gguf.static.hf.space/inspect.html) in the inspector, choose a context and cache and press **Check GPU split**. With [the CLI extension](https://github.com/paul-cch/hf-gguf#install) and `llama-fit-params` on your PATH, you can also run this example directly.

```sh
hf gguf fit --hub magnitudedev/Muse-Glimmer-1.5-30B-GGUF:IQ3_XXS -c 32k --kv q8_0/q4_0 --gpu-layers 0,26,all --save fit.json
```

Open `fit.json` here and enter both budgets. On software Vulkan, 26 layers needed 4,687 MiB on the device and 6,479 MiB in RAM. The checker read 13.17 MB of GGUF data for this 11.29 GB file. Physical GPUs can differ. Use trusted public models and leave room for the runtime. [Method, limits and a sample report](https://github.com/paul-cch/which-gguf/tree/v1.11.0/tools/fit)

## How can I check every GPU layer count?

In [hf gguf 1.10](https://github.com/paul-cch/hf-gguf#install), replace `0,26,all` with a range like `0..45`. The checker asks your local llama.cpp build for a separate allocation plan at each count. You can compare up to 129 settings.

[Try it with Nanbeige 4.3 3B](https://paulccg-which-gguf.static.hf.space/nanbeige/index.html). The 22 transformer blocks run twice, so there are 44 cache slots. On software Vulkan the first 23 requests put just 12 KiB of model weights on the device. [See how the split changes at 24](https://paul-cch.github.io/which-gguf/nanbeige/#q=Q4_K_M&ngl=24&ctx=16384&kv=q5_1).

## Can I check a Vulkan driver before downloading Neutrino-2?

Yes. The [Linux Vulkan kit](https://github.com/paul-cch/which-gguf/tree/neutrino-vulkan-v1.0.0/tools/neutrino/vulkan) includes a check for the packed operations in the [5.23 GB Trellis GGUF](https://huggingface.co/paulccg/Neutrino-2-Trellis) of Neutrino-2 by Fermion Research. It can compare several offload settings without downloading the model. I tested with software Vulkan on a CPU.

From the extracted kit, run `./neutrino --fit -c 8K -ngl 0,32,40,48,all --json > fit.json`. Open `fit.json` in **Read a log**. Check both the host and device weights. Even if you request every layer, some operations can stay on the CPU.

Powered by Neutrino, Fermion Research

## Which models fit my Mac?

[Compare two amounts of unified memory](https://paul-cch.github.io/which-gguf/mac/) using 46,032 Apple M3 plans. The comparison lets you see what changes if you use a smaller KV cache. To check a specific file, run the local helper with `--device MTL0 --gpu-layers all`, import the result here and select shared memory. Keep room for macOS and other apps.

## How many expert layers should I move?

[Try 41 settings on Qwen4 35B](https://paulccg-llama-cpp-gguf-vram-calculator.static.hf.space/#repo=unsloth/Qwen4-35B-A3B-GGUF&quant=UD-IQ4_XS&ctx=32768&kv=q8_0&ncmoe=1). In our Apple Metal plan, increasing `-ncmoe` from 14 to 16 moved 832 MiB from device to host. The Mac uses one pool, and the total stayed at 30,653 MiB. On software Vulkan, those weights were already on the host.

Choose **Plan a GGUF → Offload → CPU expert layers** for any of the 614 indexed builds with routed experts. Run the command, paste the JSON and enter the memory you can spare. The viewer finds the lowest tested count that fits each budget. For other contexts or GPU configurations, check the plan on your own hardware.

[Compare 55 Qwen4 builds on both backends](https://paul-cch.github.io/which-gguf/moe/layers/) · [Methods and reproducible commands](https://github.com/paul-cch/which-gguf/blob/main/tools/moe/experts.md)

## Which mixture-of-experts models fit?

[Enter your available VRAM and system RAM](https://paulccg-which-gguf.static.hf.space/moe/index.html). With 7 GiB of VRAM and 20 GiB of RAM available, 296 of 614 builds fit both budgets at 32K with an F16 KV cache. Choose a file to compare cache requests. Use **Copy GPU check** to check it on your own hardware, then paste the JSON here.

## Can an 8 GiB GPU run a 15.73 GB model?

[Compare seven plans for Inkling 2 Mini](https://paulccg-llama-cpp-gguf-vram-calculator.static.hf.space/#inkling). Keep 1 GiB of VRAM free for other uses. At 32K context with F16 keys and values, requesting 4 GiB for the expert cache leaves 1,009.48 MiB of the remaining budget. Asking for 5 GiB goes over by 5.23 MiB. Both plans use 14,415 MiB of system RAM.

These are software Vulkan plans from llama.cpp b13638. The expert weights stay in system RAM even when a GPU caches some of them. The context column includes that extra allocation. Physical devices can allocate differently. We did not measure speed.

Choose **Plan a GGUF → Offload → Expert cache** for any of the [614 builds with routed tensors](https://github.com/paul-cch/which-gguf/blob/main/data/moe-builds.csv). The command runs on your hardware. [See the method and the 12 original-header checks](https://github.com/paul-cch/which-gguf/blob/main/tools/moe/inkling.md).

## Why count CPU_REPACK?

For [Qwen2.5 1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) at 16K with an F16 cache and Q4_K_M weights, the Host row reports 994 MiB. A separate CPU_REPACK row holds 596 MiB of weights. Together the rows add up to 1,590 MiB.

Across [2,185 GGUF builds](https://huggingface.co/datasets/paulccg/which-gguf/blob/main/verification/fit-print.csv), 597 had a CPU_REPACK buffer of at least 1 GiB on the Linux x86-64 machine used for these checks. Repacking depends on the processor and build. Logical allocations can differ from peak resident memory.

## Check whole layers offline

Install a recent [llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/b13638) with `llama-fit-params` and `--log-jsonl`. Download the [offline helper](https://github.com/paul-cch/which-gguf/releases/download/v1.11.0/which-gguf-device.pyz) and run it with Python 3.10+.

```sh
python3 which-gguf-device.pyz unsloth/Qwen3.5-9B-GGUF --quant Q4_K_M --context 32k --gpu-layers 0,8,16,all --offline --json
```

To compare every CPU expert count, save [the Qwen4 comparison](https://github.com/paul-cch/which-gguf/releases/download/v1.8.0/qwen4-experts.html) alongside the helper. Open it in your browser and choose the same publisher and weights as the command below. It works offline.

```sh
python3 which-gguf-device.pyz unsloth/Qwen4-35B-A3B-GGUF --quant UD-IQ4_XS -c 32k --kv q8_0 --n-cpu-moe 0..40 --offline --json
```

The templates describe the tensor shapes, storage types and offsets of the indexed builds. The helper creates temporary sparse files, calls the local planner in offline mode and removes the files. Use a temporary drive that supports sparse files. The helper also accepts a local GGUF with `--file`. Neither check runs inference.

[Offline viewer](https://github.com/paul-cch/which-gguf/releases/download/v1.11.0/llama-memory.html) · [Pick a GGUF for your RAM budget](https://huggingface.co/spaces/paulccg/which-gguf) · [Source and validation](https://github.com/paul-cch/which-gguf#device-check) · [Report a mismatch](https://github.com/paul-cch/which-gguf/issues/new)

Part of Which GGUF? Code is MIT licensed. The original measurements are CC0. The embedded Inter and IBM Plex Mono fonts use the SIL Open Font License.
