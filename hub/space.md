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
models:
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

Choose your memory and context window to see which of 2,185 GGUF builds fit. Paste a Hugging Face model link, compare up to four files and copy a llama.cpp command. The picker reads a small index and leaves the weights on the Hub.

**[Which coding model fits my GPU?](https://paulccg-which-gguf.static.hf.space/coding-models/split/index.html)** Set separate limits for RAM and VRAM. Compare 70 GGUF builds by OpenEvals score, move layers between CPU and GPU and see which combinations fit. The 57,942 plans use software Vulkan. [Check your own GPU](https://github.com/paul-cch/which-gguf/releases/tag/coding-fit-v1.1.0) without downloading the weights.

**[How fast is my GGUF?](https://paulccg-which-gguf.static.hf.space/llama-bench/index.html)** Open a `llama-bench` report to compare speed at different points in a chat. In our one-thread CPU example, SmolLM2 generated 47.82 tokens/s with an empty cache and 13.48 with 3,072 tokens already in it. The file stays in your browser. [Try a time budget for a coding task](https://paulccg-which-gguf.static.hf.space/llama-bench/index.html#task=ISTA-DASLab%2FMuse-Glimmer-1.5-30B-GSQ-RCO-GGUF%3AIQ2_XS).

**[Browse the data](https://paulccg-which-gguf.static.hf.space/data/index.html)**. Filter 50 tables on your device and copy the DuckDB query for any result. Try [a 16 GiB laptop](https://paulccg-which-gguf.static.hf.space/data/index.html#example=laptop) or [a 16 GiB Mac](https://paulccg-which-gguf.static.hf.space/data/index.html#example=mac). [Get the offline reader](https://github.com/paul-cch/which-gguf/releases/download/coding-fit-v1.1.0/gguf-data.html) · [Download Parquet and SQL](https://github.com/paul-cch/which-gguf/releases/download/coding-fit-v1.1.0/which-gguf-data.zip)

**[What KV cache did llama.cpp use?](https://paulccg-which-gguf.static.hf.space/coding-models/cache/index.html)** The four Inkling 2 Mini builds all defaulted to F16 keys and values. At 262,144 tokens, the CPU planner reserved 8.80 GB for context with F16, 4.68 GB with Q8_0 and 2.48 GB with Q4_0. Check the log for your own run locally.

**[Three codes in a million tokens](https://paulccg-which-gguf.static.hf.space/recall/index.html)**. Loyal Puli 1.5 found them in 19 min 7 s on one A100. The same text used 1,899,693 tokens on SmolLM2. [Try fresh codes](https://paulccg-which-gguf.static.hf.space/recall/index.html#try), [count a prompt with llama.cpp](https://paulccg-which-gguf.static.hf.space/recall/index.html#counter) or [download the offline kit](https://github.com/paul-cch/which-gguf/releases/download/three-codes-v1.0.0/three-codes.zip). Powered by Loyal Puli 1.5 by [Loyal](https://loyal.ai).

**[Which Neutrino-2 fits on a CPU?](https://paulccg-which-gguf.static.hf.space/neutrino-cpu/index.html)** At 8K with F16 cache, llama.cpp estimated 5,639 MiB for [5.23 GB Trellis](https://huggingface.co/paulccg/Neutrino-2-Trellis) and 18,430 MiB for [18.65 GB Q5_0](https://huggingface.co/paulccg/Neutrino-2-GGUF). Trellis needs the [custom Linux build](https://github.com/paul-cch/which-gguf/releases/tag/neutrino-cpu-v1.0.0). Q5_0 works with stock llama.cpp. On a short prompt, Trellis decoded at [2.24 tokens/s with the AVX2 patch and 0.18 without it](https://paulccg-which-gguf.static.hf.space/neutrino-cpu/index.html#speed) on four Linux CPU threads. [Plan GPU offload](https://paulccg-which-gguf.static.hf.space/neutrino-2/index.html) · [Fix blank replies](https://paulccg-which-gguf.static.hf.space/neutrino-2/index.html#empty). Powered by Neutrino, Fermion Research.

**[Try a smaller KV cache in your browser](https://huggingface.co/spaces/paulccg/kv-cache-lab)**. What did the goalkeeper watch rise into the air? With SmolLM2 and Q4_K_M weights, F16 and Q8 favor “ball”. Q4 favors “crowd”. [Try the sentence](https://paulccg-kv-cache-lab.static.hf.space/index.html#n=30&w=q4), browse 64 saved examples or score your own text locally.

**[How much does a smaller KV cache change?](https://paulccg-which-gguf.static.hf.space/kv-precision/index.html#model=qwen4&cache=q8&ctx=16384)** At 16K, Qwen4 got 2,448 of 4,092 next tokens right with either Q8 or F16. It changed 193 predictions, gaining 44 correct ones and losing 44. Compare Qwen4 and Muse Glimmer on four passages at 2K and 16K, or [save the offline viewer](https://github.com/paul-cch/which-gguf/releases/tag/kv-precision-v1.0.0).

**[100 answers changed. The score stayed the same.](https://paulccg-which-gguf.static.hf.space/kv-choices/batch/index.html)** On 1,267 WinoGrande questions, Qwen4 got 903 right with F16 and 903 with Q4 cache when we scored one sentence at a time. In batches of up to eight, Q4 got 17 fewer right. [Compare the two layouts offline](https://github.com/paul-cch/which-gguf/releases/tag/qwen4-batching-v1.0.0). [Compare 13 GGUF files](https://paulccg-which-gguf.static.hf.space/kv-choices/index.html#model=qwen3-06-q4&cache=q4) on the same questions. Q8 changed fewer answers than Q4 on every file.

**[Can I reuse my GGUF table?](https://paulccg-which-gguf.static.hf.space/reuse/index.html)** Switch Unsloth’s DeepSeek Flash 1214 from `UD-IQ2_XXS` to `UD-Q2_K_XL` and **skip 135.17 GB**. Part 6 of the first build contains the same table as part 7 of the second. Check 1,054 ways to switch DeepSeek or Qwen4 builds, verify a local file and copy the `--ple` command. [Same size, different tensor](https://paulccg-which-gguf.static.hf.space/reuse/index.html#from=qwen4/unsloth/UD-IQ2_XXS&to=qwen4/AtomicChat/AD-Q4-Quality) · [Offline tools](https://github.com/paul-cch/which-gguf/releases/tag/gguf-reuse-v1.0.0) · [How we checked](https://github.com/paul-cch/which-gguf/tree/main/tools/table_reuse)

**[Which models fit a 16, 24 or 32 GiB Mac?](https://paulccg-which-gguf.static.hf.space/mac/index.html)** At 32K with F16, our Apple M3 plans put **59 model names within budget at 16 GiB, 85 at 24 GiB and 95 at 32 GiB**. We kept 4 GiB free and chose files labelled 4-bit or higher. [Changing only the cache](https://paulccg-which-gguf.static.hf.space/mac/index.html#memory=16&reserve=4&ctx=32768&kv=f16&bits=4&tab=cache) brings four more names within the 16 GiB budget. [Check an example on a 32 GiB Mac](https://paulccg-which-gguf.static.hf.space/#device=mac&memory=32&reserve=4&ctx=32768&kv=q8_0&repo=unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF&quant=UD-IQ2_XXS).

**[Why can two CPU expert layers save zero VRAM?](https://paulccg-which-gguf.static.hf.space/moe/layers/index.html)** Check all 40 blocks of each Qwen4 build. In 33 of 55 builds all routed experts started on the host with the software Vulkan driver. Check your own GPU before choosing a setting.

**[Can an 8 GiB GPU run a 15.73 GB model?](https://paulccg-which-gguf.static.hf.space/moe/index.html)** For Inkling 2 Mini UD-IQ4_XS at 32K, a 4 GiB expert cache request uses 6.01 GiB of VRAM and 14.08 GiB of RAM. A 5 GiB request goes 5.23 MiB over a 7 GiB VRAM budget. Compare your two budgets across 614 builds or paste a Hugging Face file link. These are software Vulkan plans with a separate [check for your hardware](https://paulccg-which-gguf.static.hf.space/device/index.html#inkling).

**[How much does a larger expert cache save?](https://paulccg-which-gguf.static.hf.space/moe/replay/index.html)** On Granite 1B, raising the cache from 256 to 384 MiB cut small-batch uploads from 7.07 to 2.99 GiB on software Vulkan. [Replay Inkling’s CPU route](https://paulccg-which-gguf.static.hf.space/moe/replay/index.html#trace=inkling-map), compare Qwen4 or [read your llama.cpp log locally](https://paulccg-which-gguf.static.hf.space/moe/replay/index.html#logs).

**Already picked a GGUF?** [Find your longest context](https://paulccg-which-gguf.static.hf.space/context-length/index.html). On a 16 GiB laptop with 3 GiB kept free, Glimmer 1.5 UD-IQ3_XXS fits a planned chat window of 51,968 tokens with F16. With Q8 keys and Q4 values, the estimate rises to 133,376 tokens. Both figures include the reply. A smaller cache can change the answers.

**Why does scoring need so much RAM?** At 8,192 tokens, the stock llama.cpp b13638 scorer copies 768 MiB of scores for SmolLM2-135M. We tested a change that scores a batch at a time. Median peak memory dropped from 1,222 MiB to 467 MiB. Both builds printed 22.3733 perplexity on one chunk. [Compare the measurements](https://paulccg-which-gguf.static.hf.space/context-length/index.html#measured-scoring) · [Reproduce the test](https://github.com/paul-cch/which-gguf/blob/main/tools/cache_study/scoring.md).

**Try the [two-model comparison](https://paulccg-which-gguf.static.hf.space/#repo=unsloth/Qwen3-4B-Instruct-2507-GGUF&quant=Q4_K_M&ctx=131072&memory=16&reserve=3&kv=f16&device=cpu&pin=unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M&pin=unsloth/Qwen3.5-4B-GGUF:Q4_K_M)**. Two four-bit files are close in size. At 128K tokens with an F16 cache, one needs 20.43 GiB and the other needs 6.75 GiB in planned CPU buffers.

**Checking a GPU or a Mac?** [Plan on your own hardware](https://huggingface.co/spaces/paulccg/llama-cpp-gguf-vram-calculator) with the local llama.cpp helper. You can compare offload settings before downloading weights, or paste a memory table to see how much each buffer uses. The viewer processes logs in your tab.

**Already have a file?** [Open the GGUF inspector](https://paulccg-which-gguf.static.hf.space/inspect.html). It runs llama.cpp in your browser. Local files stay on your device. For a public Hugging Face link, it asks before reading up to 20 MiB from the first file and 256 KiB from each additional part.

[Try SmolLM2-360M outside the index](https://paulccg-which-gguf.static.hf.space/inspect.html#url=https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF/blob/7be6f65f1db715fe5dc5a4634c0d459b4eed42ec/SmolLM2-360M-Instruct-Q4_K_M.gguf&ctx=8192&kv=f16). Select **Find files**, then **Check memory**. The download is 258 MiB. The 8K F16 plan needs 605 MiB. Select another cache to see how much that changes, or save the complete table as a CSV.

**Prefer the terminal?** The [hf gguf extension](https://github.com/paul-cch/hf-gguf) reads your RAM locally. Add `--device mac` to use Metal plans or [download the offline Python picker](https://github.com/paul-cch/which-gguf/releases/download/v1.8.0/which-gguf.pyz) with the indexes included. Use `hf gguf --cached` to look for models already on your machine or `hf gguf --keep-free 20` to check which downloads leave 20 GiB free on the cache drive.

```sh
hf extensions install paul-cch/hf-gguf
hf gguf
```

Changing Qwen4 or DeepSeek 1214 builds? Run `hf gguf switch --cached` to look for reusable tables. To check a standalone file, run `hf gguf switch --file ./table.gguf --prove`. Both checks work offline with [extension 1.8.0](https://github.com/paul-cch/hf-gguf/releases/tag/v1.8.0).

## Check the download

**[Do I have the same model twice?](https://github.com/paul-cch/hf-gguf#do-i-have-the-same-gguf-twice)** Run `hf gguf scan --hub --ollama` to check both caches. Add `--verify` to compare matching sizes by SHA-256. Hard links count once. The scan never deletes or uploads files.

**[Why did `null` come back as `"None"`?](https://paulccg-which-gguf.static.hf.space/tool-calls/index.html)** We asked Qwen3.5-0.8B to repeat 22 tool calls. The original template preserved 19 calls and a one-line override preserved 21. Both Q3_K_M and Q4_K_M gave the same answers. Check your GGUF locally, try a JSON value or [run the offline checker](https://github.com/paul-cch/which-gguf/releases/tag/tool-calls-v1.0.0).

**[Does your Cascade 3 GGUF add an extra token?](https://paul-cch.github.io/which-gguf/cascade-3/)** All 127 builds we checked put `<s>` before the first message. With [NVIDIA’s launch option](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/discussions/17#6b2c487841bdb9e44b5883d4), all 4,572 prompt checks matched. [Check your file offline](https://github.com/paul-cch/which-gguf/releases/tag/cascade-v1.0) or [see why Q6_K saves only 32 MB over Q8_0](https://paul-cch.github.io/which-gguf/cascade-3/#compare).

**[What changes between two GGUFs?](https://paul-cch.github.io/which-gguf/gguf-diff/)** The Q8 download of Unsloth’s NemoChonk Nano adds 4.64 GB. All of it comes from 394 tensors switching from Q8_0 to BF16. The routed experts use MXFP4 in both files. Compare 2,185 builds, open a public Hugging Face URL or [check two files offline](https://github.com/paul-cch/which-gguf/releases/download/gguf-diff-v1.1/gguf-diff.html).

Have the first build already? [Check which parts of the second you need](https://paul-cch.github.io/which-gguf/gguf-diff/#a=unsloth%2FDeepSeek-V4.1-Flash-1214-GGUF%3AUD-IQ1_S&b=unsloth%2FDeepSeek-V4.1-Flash-1214-GGUF%3AUD-IQ1_M) or use [hf gguf 1.3](https://github.com/paul-cch/hf-gguf#what-changed-between-these-two-ggufs). The last 110.60 GB file in these two DeepSeek builds has the same SHA-256 digest.

```sh
hf gguf diff unsloth/DeepSeek-V4.1-Flash-1214-GGUF:UD-IQ1_S UD-IQ1_M
```

**[How fast are quantized experts?](https://paul-cch.github.io/which-gguf/expert-cpu/)** Six active expert matrices used 30.41 MB in both IQ3_S and Q3_K. IQ3_S took 2.39 to 3.12 times as much CPU time in two synthetic tests on one AVX2 thread. Compare nine formats or [run the offline Linux test](https://github.com/paul-cch/which-gguf/releases/tag/expert-cpu-v1.0) without downloading any model weights.

**[Can I keep a shard when I change publishers?](https://paul-cch.github.io/which-gguf/identify/#reuse?repo=nokeepai%2FQwen4-35B-A3B-Unbound-GGUF%4079bb72667c8003422afb3da0b9c465a890a9ad2a&have=IQ2_M-Paired%2FQwen4-35B-A3B-Unbound-IQ2_M-Paired-00001-of-00002.gguf&want=UD-Q4_K_M%2FQwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf&target=unsloth%2FQwen4-35B-A3B-GGUF%403260a77d6f04ad2a5b227b1915b6a1d148140fad)** The second file of Nokeep’s Qwen4 Unbound IQ2_M-Paired has the same size and SHA-256 as the second file of Unsloth’s UD-Q4_K_M. That leaves 23.66 GB of the 35.18 GB target to download if your copy passes verification. [Find other matches](https://paul-cch.github.io/which-gguf/identify/#reuse) or [use the offline checker](https://github.com/paul-cch/which-gguf/releases/tag/gguf-id-v1.1).

**[Which GGUF is this file or Ollama ID?](https://huggingface.co/spaces/paulccg/ollama-gguf-finder)** Drop a file into GGUF ID or paste an ID from `ollama list`. The check runs locally. If you’re switching quantization, [compare the two downloads](https://paul-cch.github.io/which-gguf/identify/#reuse?repo=unsloth%2FDeepSeek-V4.1-Flash-1214-GGUF%40d84dcdef7b153330554f89c54070152486b12b8f&have=Q8_0%2FDeepSeek-V4.1-Flash-1214-Q8_0-00001-of-00009.gguf&want=UD-Q8_K_XL%2FDeepSeek-V4.1-Flash-1214-UD-Q8_K_XL-00001-of-00009.gguf) first. Two DeepSeek V4.1 Flash builds share eight of nine files, totalling 305.62 GB. The [MXFP8 table in UD-Q8_K_XL](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/blob/d84dcdef7b153330554f89c54070152486b12b8f/engram/README.md#mxfp8-note) needs a replacement for stock llama.cpp.

**[Can I reuse Unsloth’s 110.60 GB IQ4_NL file?](https://paulccg-which-gguf.static.hf.space/coding-models/index.html#memory=256&reserve=10&q=DeepSeek+GSQ&table=standalone)** Yes, on three ISTA-DASLab DeepSeek V4.1 Flash 1214 builds. The standalone file and part 5 of UD-IQ1_S and UD-IQ1_M contain the same tensor data as ISTA’s table. Keep your file in place. The command checks its SHA-256 before it downloads the five main parts. [Check one copy against all three hashes](https://github.com/paul-cch/which-gguf/blob/main/tools/deepseek/iq4-reuse.md).

**[Which DeepSeek V4.1 Flash file can I skip?](https://paul-cch.github.io/which-gguf/deepseek-v4-1-flash/)** Keep eight parts of [Unsloth’s 1214 Q4 build](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/d84dcdef7b153330554f89c54070152486b12b8f/UD-Q4_K_XL). Replace the Q8_0 lookup table with IQ4_NL and the download drops from 506.85 to 408.54 GB. Our [experimental 43.01 GB table](https://huggingface.co/paulccg/DeepSeek-V4.1-Flash-1214-Engram-PTQ1_0-GGUF) brings it down to [340.96 GB](https://paul-cch.github.io/which-gguf/deepseek-v4-1-flash/#build=UD-Q4_K_XL&table=PTQ1_0&ctx=32768&kv=f16&have=0). Both options lose precision. The calculator shows which tables fit after you set aside free disk space.

[Download 1,584 CPU plans for 11 builds and six tables](https://github.com/paul-cch/which-gguf/releases/download/deepseek-v1.1/deepseek-1214.csv) · [Reproduce the measurements](https://github.com/paul-cch/which-gguf/blob/main/tools/deepseek/replay.md)

**[Can I run four Nemotron Dory 2.0 loops in 8 GiB?](https://huggingface.co/spaces/paulccg/nemotron-dory2-gguf)** The 128K CPU plan for maternion’s Q4_K_M drops from 10.40 to 5.90 GiB with last-loop F16 caching. This can change the answers. Leave room for your OS and runtime. [Compare the two modes](https://paul-cch.github.io/which-gguf/nemotron-dory-2/) or [get the Linux CPU kit](https://github.com/paul-cch/which-gguf/releases/tag/dory-v1.1). The [2.49 GB Last Loop GGUF](https://huggingface.co/paulccg/Nemotron-Dory2.0-4B-Last-Loop-GGUF#short-text-test) includes results for both settings on 510 predictions.

**[Both say Q8_0. Why is one Qwen4 download 10 GiB smaller?](https://paul-cch.github.io/which-gguf/qwen4-gguf-sizes/)** Compare eight builds from Unsloth, ggml-org, LM Studio and Bartowski. One embedding table accounts for 93% of the size difference between the Unsloth and ggml-org Q8_0 sets. [Browse all four publishers on the Hub](https://huggingface.co/collections/paulccg/qwen4-35b-a3b-gguf-sizes-across-four-publishers-6b2b257e38ca2fa26b12442f).

For another example, open [gpt-oss-120b Q8_0](https://paulccg-which-gguf.static.hf.space/#repo=unsloth/gpt-oss-120b-GGUF&quant=Q8_0&memory=96&reserve=4&ctx=32768&kv=f16&device=cpu) or [Inkling-2-Mini UD-Q4_K_M](https://paulccg-which-gguf.static.hf.space/#repo=unsloth/Inkling-2-Mini-GGUF&quant=UD-Q4_K_M&memory=24&reserve=3&ctx=32768&kv=f16&device=cpu). Choose **Files & details** and expand the tensor types. Most of the bytes use MXFP4 in the first model and NVFP4 in the second.

## Compare CPU memory and answers

**[Which coding model fits my RAM?](https://paulccg-which-gguf.static.hf.space/coding-models/index.html)** Compare 70 GGUF builds by [OpenEvals](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard) score and planned CPU memory. With 3 GiB kept free at 32K and F16, [18 fit on a 16 GiB machine](https://paulccg-which-gguf.static.hf.space/coding-models/index.html#memory=16) and [39 fit on a 32 GiB machine](https://paulccg-which-gguf.static.hf.space/coding-models/index.html#memory=32). The scores come from separate GPU runs. You can [require a grade on all 201 tasks](https://paulccg-which-gguf.static.hf.space/coding-models/index.html#coverage=complete) or [compare the same eight builds across four benchmarks](https://paulccg-which-gguf.static.hf.space/coding-models/index.html#metric=tb41&common=1).

**[Which Glimmer fits 16 GiB?](https://paulccg-which-gguf.static.hf.space/coding-models/index.html#memory=16&reserve=3&pair=ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF:IQ3_XXS)** With 32K context and F16 cache, ISTA’s IQ3_XXS needs 12.36 GiB on CPU. IQ2_XS needs 10.84 GiB. The larger file led by 0.15 points on the OpenEvals board. On tasks both runs graded, the smaller file led by 0.14. The 95% interval includes zero, so either order is plausible. You can compare memory, hardware and task counts for all 50 pairs.

**[Q8 cache or Q3 weights?](https://paul-cch.github.io/which-gguf/cache-vs-weights/)** Changing the cache saved more memory in 7 of 56 matched model pairs at 8K tokens and 42 at 128K. Check your model in the interactive guide.

**[Q8 keys or Q8 values?](https://paul-cch.github.io/which-gguf/kv-cache/)** On Qwen2.5 0.5B Instruct, Q8 keys and Q4 values gave a perplexity of 12.53. Swapping them raised it to 114.87. Both used 10.50 MiB of context memory. [See the six models](https://paul-cch.github.io/which-gguf/kv-cache/#six) or [check the memory cost for your own GGUF](https://paul-cch.github.io/which-gguf/kv-cache/#budget).

**[What changes when you compress the KV cache?](https://paulccg-which-gguf.static.hf.space/cache-vs-weights/index.html#quality)** In 172,032 next-token predictions, Q8 stayed closest to the F16 cache on all six small models. With Q4 cache the top choice changed 63.9% of the time on Qwen2.5 0.5B and 6.5% on Qwen3.5 0.8B. [Compare the trade-off at your RAM budget](https://paulccg-which-gguf.static.hf.space/cache-vs-weights/index.html?test=Qwen2.5-0.5B-Instruct&free=50&prefix=all#quality-panel).

**[Can I reuse my Qwen4 mmproj?](https://paulccg-which-gguf.static.hf.space/mmproj/index.html)** All 334 vision tensors match across 54 BF16 files from 53 repositories. Unsloth’s header is 96 bytes longer than ISTA-DASLab’s. Everything after it is identical. Check your file in your browser before downloading another 903 MB.

**Using images?** [Check text and vision together](https://paulccg-which-gguf.static.hf.space/vision.html). Explore 234,984 memory plans for 171 vision files matched to 941 text builds. The [469 MiB Qwen4 Q8 projector](https://huggingface.co/paulccg/Qwen4-35B-A3B-mmproj-GGUF) adds 717 MiB to the default CPU plan. Set the image limit to 256 tokens and the extra allocation falls to 499 MiB. A smaller image budget can lose detail. [See how the answers changed on 100 chart questions](https://paul-cch.github.io/which-gguf/qwen4-vision/#answers).

**[Does MTP speed up llama.cpp?](https://paulccg-which-gguf.static.hf.space/mtp-speed/index.html)** A two-token draft helped five prompts and slowed down five on our Linux CPU. See all 100 requests, filter for identical output tokens or [open your own timings offline](https://github.com/paul-cch/which-gguf/releases/tag/mtp-speed-v1.0).

**[Does this GGUF include MTP?](https://paulccg-which-gguf.static.hf.space/mtp/index.html)** Check a file before trying speculative decoding. Of 2,185 builds, 169 include prediction weights and 199 more pair with a separate draft. [Qwen3.5 0.8B Q8_0](https://paulccg-which-gguf.static.hf.space/mtp/index.html#repo=ggml-org/Qwen3.5-0.8B-GGUF&quant=Q8_0) has the block, while [Q4_0](https://paulccg-which-gguf.static.hf.space/mtp/index.html#repo=ggml-org/Qwen3.5-0.8B-GGUF&quant=Q4_0) leaves it out. Get the exact llama-server command and [test the speed on your own CPU](https://github.com/paul-cch/which-gguf/blob/main/tools/mtp/benchmark.md).

**Gemma 4 memory correction.** If you saved the v1.5.0 MTP table or offline tools, [get v1.5.1](https://github.com/paul-cch/which-gguf/releases/tag/v1.5.1). The old table reserved a full cache for sliding-window layers. The corrected plans use llama-server’s default window. The text picker already used that setting.

## Run a specific model

**[Can Mistral 5 Nano see your tools?](https://huggingface.co/spaces/paulccg/mistral-5-nano-gguf-check)** Seven of 31 GGUF builds left out the weather function. Check your file locally, get the 4,959-byte template and [plan RAM up to 1M tokens](https://paul-cch.github.io/which-gguf/mistral-5-nano/#memory).

**[How much RAM does Muse Glimmer 1.5 need?](https://paulccg-which-gguf.static.hf.space/muse-glimmer/index.html)** Compare F16, Q8, mixed Q8/Q4 and Q4 caches from 2K to 1M context. Include DFlash-2, choose a [smaller vision file](https://huggingface.co/paulccg/Muse-Glimmer-1.5-30B-mmproj-GGUF) or check GPU offload on your machine.

**[Does Q8 vision change Glimmer’s answers?](https://paul-cch.github.io/which-gguf/muse-glimmer/?a=q8&b=bf16#answers)** On 100 chart questions, switching from BF16 to Q8_0 saved 1.80 GB and changed six answers. Two correct answers became wrong. [Compare all six files offline](https://github.com/paul-cch/which-gguf/releases/download/glimmer-v1.2/muse-glimmer.html).

**[Can a 16 GiB computer run Pack of Pups?](https://paulccg-which-gguf.static.hf.space/pack-of-pups/index.html)** On six short requests at 2K context, the [16.00 GB IQ2_XS Mix](https://huggingface.co/paulccg/Pack-of-Pups-IQ2_XS-GGUF) peaked at 11.48 GiB and Q2_K at 13.63 GiB. Longer chats can use more RAM. Compare 144 CPU plans and see where the two files disagreed on 4,096 predictions.

**[Run Loyal 6GB without patching llama.cpp](https://paulccg-which-gguf.static.hf.space/loyal-6gb/index.html)**. Download the [6.16 GB TQ1_0 GGUF](https://huggingface.co/paulccg/Loyal-6GB-TQ1_0-GGUF) or convert the original locally in your browser. A short chat used 6.30 GiB of RAM on a Linux CPU. The [experimental MTP version](https://huggingface.co/paulccg/Loyal-6GB-MTP-GGUF) shares vocabulary weights. [Add it with a 239 MB download](https://paul-cch.github.io/which-gguf/loyal-6gb/#mtp).

**[Why did a smaller Qwen4 file use more RAM?](https://paulccg-which-gguf.static.hf.space/qwen4-ple/answers/index.html)** Switching from IQ4_NL to Q1_0 saved 8.05 GiB on disk. Peak RAM rose by 214 MiB in our Linux CPU test. With [on-demand loading](https://paulccg-which-gguf.static.hf.space/qwen4-ple/answers/index.html#from=q1&to=q1-on), the Q1_0 peak fell by 572 MiB and all 1,267 scores stayed the same. [Compare four tables on CPU, Apple M3 and software Vulkan](https://paulccg-which-gguf.static.hf.space/qwen4-ple/index.html) or [check your own machine](https://github.com/paul-cch/which-gguf/releases/tag/qwen4-ple-fit-v1.0.0) without downloading weights.

**[Qwen4-35B-A3B in 15.23 GiB on disk](https://paulccg-which-gguf.static.hf.space/qwen4-engram/index.html)** with a smaller lookup table. Compare 4,096 predictions per version, check CPU memory and get the command for [the smaller files](https://huggingface.co/paulccg/Qwen4-35B-A3B-Engram-GGUF). You can reuse Unsloth’s UD-IQ2_XXS or UD-Q3_K_XL first file.

**[Run Loyal’s 7.60 GB Puli 1.5 GGUF on Linux](https://paulccg-which-gguf.static.hf.space/loyal-puli-1-5/index.html#layout=TQ1_G&ctx=4096)**. The [AVX2 kit](https://github.com/paul-cch/which-gguf/tree/puli-tq1g-v1.0.0/tools/puli/ternary) includes Loyal’s llama.cpp patch, chat and a local API. [Check your CPU and RAM](https://paulccg-which-gguf.static.hf.space/loyal-puli-1-5/index.html#layout=TQ1_G&run=plan) with a 9.8 MB download. If you have the TQ1_G file, use it in place. [See the CPU results](https://paulccg-which-gguf.static.hf.space/loyal-puli-1-5/index.html#tested-tq). Powered by Loyal Puli 1.5 by [Loyal](https://loyal.ai).

**[Run Loyal Puli 1.5 on a CPU](https://paulccg-which-gguf.static.hf.space/loyal-puli-1-5/index.html)**. Keep the 6.98 GB packed download or compare Loyal’s 16.94 GB Q4_K_M to our 19.25 GB conversion. The two GGUFs share a filename. Open either file in the guide to identify it locally. [Reuse the original files](https://github.com/paul-cch/which-gguf/tree/puli-cpu-v0.3.1/puli-cpu) or [serve a local Chat Completions API](https://paulccg-which-gguf.static.hf.space/loyal-puli-1-5/index.html#layout=packed&run=api&files=folder).

**[Why can Puli 1.5 reserve 13 GiB for a short prompt?](https://paulccg-which-gguf.static.hf.space/loyal-puli-1-5/index.html#cuda)** On a 157-token prompt, `--max-tokens 512` cuts the packed CUDA runner’s full-attention cache to 8.49 MiB. Change either token count to see what the cache needs. We checked tensor shapes on CPU. Other allocations add to peak VRAM.

**[Can Puli use 500K or 1M tokens?](https://paulccg-which-gguf.static.hf.space/recall/index.html#results)** The original packed checkpoint returned all three codes in order on one lookup at each length. PyTorch allocation peaked at 14.582 GB at 500K and 21.242 GB at 1M. The advertised window stays at 131,072. [See the method and timings](https://github.com/paul-cch/which-gguf/blob/three-codes-v1.0.0/tools/puli/context/long.md).

Powered by Loyal Puli 1.5 by [Loyal](https://loyal.ai) with the original weights and quantized activations. The [mixed Q4_K_M GGUF](https://huggingface.co/paulccg/Loyal-Puli-1.5-30B-GGUF) is based on Loyal Puli 1.5 by [Loyal](https://loyal.ai).

**[Can a 16 GiB laptop run Loyal Puli 30B?](https://paulccg-which-gguf.static.hf.space/loyal-puli-30b/index.html)** We measured 7.73 GiB peak process memory with the mapped Linux CPU files and 18.16 GiB with the llama.cpp GGUF on eight short prompts. Pick a layout and check the command for your machine.

Already have the 7 GB download? [Start a local Puli 1.0 API without vLLM](https://paulccg-which-gguf.static.hf.space/loyal-puli-30b/index.html#layout=original&run=api&files=folder&packing=compact). Reuse your folder and stream a reply from Python. [Server and client](https://github.com/paul-cch/which-gguf/tree/main/tools/puli/server)

**[Try packed Puli on NVIDIA](https://paulccg-which-gguf.static.hf.space/loyal-puli-30b/cuda.html)**. Test CUDA before downloading weights. Current 1.0 and 1.5 files pass the checksum check. If an older 1.0 download stops at `Checksum failed for README.md`, [reuse your files](https://paulccg-which-gguf.static.hf.space/loyal-puli-30b/cuda.html#checksum). Loyal’s own checker passed all 72 entries in a separate folder. We haven’t tested Puli 1.0 on a GPU.

Powered by Loyal Puli 30B by [Loyal](https://loyal.ai) with the original files. Based on Loyal Puli 30B by [Loyal](https://loyal.ai) with the AVX2 repack or the mixed Q4_K_M conversion.

## Before downloading

1. Set your memory pool and how much to keep free. Use the memory of one device.
2. Select a context window. Try **Fits 4-bit+** to hide models that only fit with more aggressive compression.
3. Pick a cell in the memory map. **Files & details** shows the exact files, hashes and a command pinned to the original revision.
4. Choose **Compare** to keep a build on screen. **Share** copies a link or saves an image.

The [dataset](https://huggingface.co/datasets/paulccg/which-gguf) contains 46,032 CPU plans and 46,032 Apple M3 plans for 2,185 builds. The picker uses the real file sizes and accounts for split downloads. Its default example uses Qwen3.5-9B. Other useful cases include Qwen4-35B-A3B for multi-file downloads, Qwen3.8-27B for long contexts and Gemma 4 12B for sliding-window attention.

In GPU mode the grid compares all planned buffers with VRAM alone. A file over that budget can still work with partial offload. For 614 mixture-of-experts builds, the result links to a separate calculator and a hardware check. Both keep expert weights in RAM and vary the GPU cache. GPU estimates in the grid use CPU plans as an approximation. Mac mode adds the Metal and host allocations reported on Apple M3, plus 2 MiB for rounding. Open the Apple M3 details to see how much memory a single chat output can save. [Nine runs on SmolLM2](https://github.com/paul-cch/which-gguf/tree/main/tools/metal#check-the-server) show why this matters. Actual device allocations and peak process memory vary. The main grid covers text. The separate vision calculator combines text and image buffers on CPU. No inference runs when you visit the Space.

The picker reads a public, versioned data file. Searches and settings stay in your tab unless you share them. Across [all 46,032 plans](https://github.com/paul-cch/which-gguf#how-close-are-the-two-planners), the browser and Linux planners agreed on context and compute buffers. Linux reserved more memory for weights in 58 builds. When the inspector recognises those headers, you can switch between both estimates.

[Use the command line](https://github.com/paul-cch/which-gguf#command-line) to check one model or get a list in JSON. The [agent skill](https://github.com/paul-cch/which-gguf#agent-skill) and [offline MCP server](https://github.com/paul-cch/which-gguf#offline-mcp-server) use the same snapshot.

[Four examples for 16 GiB](https://huggingface.co/collections/paulccg/which-gguf-local-llms-on-16-gib-of-ram-6b2b12e2f4cc786c141c8023) · [All ten tools offline (ZIP)](https://github.com/paul-cch/which-gguf/releases/latest/download/which-gguf-offline.zip) · [Source, CLI and runtime checks](https://github.com/paul-cch/which-gguf) · [Report a mismatch](https://github.com/paul-cch/which-gguf/issues/new)

Code is MIT licensed. The original memory index is CC0. Inter and IBM Plex Mono use the SIL Open Font License. Model terms remain with the original publishers.
