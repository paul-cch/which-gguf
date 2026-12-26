# Which GGUF?

**Find a local LLM that fits your RAM or VRAM before you download it.** Pick your memory and context length, or paste a public Hugging Face link. Which GGUF? compares 2,185 builds and gives you the files and llama.cpp command for the one you choose.

[Open the calculator](https://huggingface.co/spaces/paulccg/which-gguf) · [Check a GGUF file](https://paulccg-which-gguf.static.hf.space/inspect.html) · [Save a browser shortcut](https://paul-cch.github.io/which-gguf/#shortcut) · [Download the offline kit](https://github.com/paul-cch/which-gguf/releases/download/v1.11.0/which-gguf-offline.zip)

[![Qwen3-4B-Instruct-2507 is 2.33 GiB on disk and needs 20.43 GiB of planned CPU memory at 128K. Qwen3.5-4B is 2.55 GiB on disk and needs 6.75 GiB. Both use Q4_K_M weights and an F16 cache.](media/cover.png)](https://paulccg-which-gguf.static.hf.space/#repo=unsloth/Qwen3-4B-Instruct-2507-GGUF&quant=Q4_K_M&ctx=131072&memory=16&reserve=3&kv=f16&device=cpu&pin=unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M&pin=unsloth/Qwen3.5-4B-GGUF:Q4_K_M)

## Why check the context window?

Say you have **16 GiB of RAM** and leave 3 GiB for the OS and other apps. Both files above fit at 8K. At 128K, Qwen3 needs 18 GiB just to store the chat state. Qwen3.5 needs 4.05 GiB for that state.

[Open both files at 128K](https://paulccg-which-gguf.static.hf.space/#repo=unsloth/Qwen3-4B-Instruct-2507-GGUF&quant=Q4_K_M&ctx=131072&memory=16&reserve=3&kv=f16&device=cpu&pin=unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M&pin=unsloth/Qwen3.5-4B-GGUF:Q4_K_M) and switch the KV cache from **F16** to **Q8**. The plans drop to **12.00 and 4.87 GiB**. Both now fit the 13 GiB budget. These are llama.cpp buffer estimates. Leave room for runtime overhead. [Compare Q8 keys with Q8 values](https://paul-cch.github.io/which-gguf/kv-choices/#model=mixed-qwen4&cache=pair) to see how a cache change affected individual answers on 14 GGUF builds.

## Find a file

| What do you have? | What to open |
| --- | --- |
| A laptop or desktop | [CPU and RAM](https://paul-cch.github.io/which-gguf/) · [Apple silicon](https://paul-cch.github.io/which-gguf/mac/) · [Longest context](https://paul-cch.github.io/which-gguf/context-length/) |
| A graphics card | [Pick GPU layers for a 6 GiB budget](https://paul-cch.github.io/which-gguf/device/#pick) · [Split a model between GPU and RAM](https://paul-cch.github.io/which-gguf/moe/) · [Compare coding models](https://paul-cch.github.io/which-gguf/coding-models/split/) · [Check your own GPU](#device-check) · [Preview the automatic expert cache](https://paul-cch.github.io/which-gguf/moe/auto/) |
| A file or a link | [Inspect a GGUF](https://paul-cch.github.io/which-gguf/inspect.html) · [Compare two builds](https://paul-cch.github.io/which-gguf/gguf-diff/) · [Find reusable shards](https://paul-cch.github.io/which-gguf/identify/#reuse) |
| A llama.cpp server | [Context per chat](https://paul-cch.github.io/which-gguf/context-length/slots/) · [Check a startup log](https://paul-cch.github.io/which-gguf/context-length/slots/#log) · [See four requests share a cache](https://paul-cch.github.io/which-gguf/context-length/slots/#busy) |
| A speed question | [Compare two runs on the same hardware](https://paul-cch.github.io/which-gguf/llama-bench/results/) · [Q8 vs F16 on M5 Ultra](https://paul-cch.github.io/which-gguf/llama-bench/results/#matrix) · [Download the data](https://huggingface.co/datasets/paulccg/llama-bench-pairs) |
| A model that already runs | [Read a speed test](https://paul-cch.github.io/which-gguf/llama-bench/) · [Check the actual cache type](https://paul-cch.github.io/which-gguf/coding-models/cache/) · [Test tool calls](https://paul-cch.github.io/which-gguf/tool-calls/) · [Stop repeats in Pi](https://paul-cch.github.io/which-gguf/tool-calls/loops/) |

**Already have a file in mind?** Paste a Hugging Face URL, filename or `-hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M` into the search box. Even a link to part two selects the whole build. [File sizes and hashes](GUIDE.md#paste-a-file-or-a-command) covers 23,926 files from 1,124 repositories, including files without a memory plan.

**Checking one model?** [See three cache formats at up to eight context sizes](https://paul-cch.github.io/which-gguf/quick/). Drop a Hugging Face link onto the page, [download one offline HTML file](https://github.com/paul-cch/which-gguf/releases/download/gguf-quick-v1.1.0/gguf-quick.html) or [open the calculator as a Chromium popup](tools/quick/#browser-popup). Choose **Share** to save a PNG, copy Markdown for a model card or embed the calculator on your site.

The [**Will it fit?** bookmark](https://paul-cch.github.io/which-gguf/#shortcut) remembers your memory and context settings. Click it on a public Hugging Face model page to open the picker. Choose **Files & details** to copy a command pinned to the file revision. **Compare** keeps up to four files side by side.

**Publishing a GGUF?** [Make a memory table for your model card](https://paulccg-which-gguf.static.hf.space/#repo=unsloth/Qwen3.5-4B-GGUF&quant=Q4_K_M&ctx=32768&kv=f16&card=repo). Choose **Share → Model card** to copy Markdown for one file, a comparison or every indexed build in the selected repo. Readers can check the original files and try other settings.

## Command line

With a recent [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli), install the [community extension](https://github.com/paul-cch/hf-gguf) and check the Qwen3 example.

```sh
hf extensions install paul-cch/hf-gguf
hf gguf unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M -m 16 --reserve 3 -c 128K --kv q8_0
```

This prints **12.00 GiB** and a download command. It fetches a small index and leaves the weights on the Hub. Run `hf gguf` by itself to use your machine’s RAM, or add `--json` for individual buffers.

[More CLI examples](GUIDE.md#command-line) · [Offline Python picker](https://github.com/paul-cch/which-gguf/releases/download/v1.11.0/which-gguf.pyz) · [MCP bundle](GUIDE.md#offline-mcp-server) · [Agent skill](GUIDE.md#agent-skill)

## Will this GGUF fit my GPU?

Give the extension the **usable** GiB on each side. With [llama-fit-params](https://github.com/ggml-org/llama.cpp/releases/tag/b13638) on your PATH, this checks which split fits 12 GiB of RAM and 6 GiB of VRAM. It prints download and server commands. You choose whether to run them.

```sh
hf gguf fit unsloth/Muse-Glimmer-1.5-30B-GGUF --quant UD-IQ3_XXS -c 32k --kv q8_0/q4_0 --ram 12 --vram 6
```

[Move the slider from 26 to 27 layers](https://paul-cch.github.io/which-gguf/device/#pick). On software Vulkan, the device plan rose from **6,100 to 6,306 MiB** and crossed the budget. Your backend may put the weights elsewhere. For automatic limits, replace both budgets with `--pick`. For one shared memory pool, use `--unified 12`. [How the search works](tools/fit/#pick-a-split)

**Outside the index?** Check a trusted public file by reading its header. This example uses a different Glimmer build and three layer settings.

```sh
hf gguf fit --hub magnitudedev/Muse-Glimmer-1.5-30B-GGUF:IQ3_XXS -c 32k --kv q8_0/q4_0 --gpu-layers 0,26,all --save fit.json
```

[Open fit.json locally](https://paul-cch.github.io/which-gguf/device/) and enter the RAM and VRAM you can spare. The viewer picks the largest tested layer request within both budgets. Our software Vulkan check read 13.17 MB of GGUF data for this 11.29 GB file. It planned 4,687 MiB on the device and 6,479 MiB in RAM at 26 layers. Your backend can differ.

[Choose another file](https://paulccg-which-gguf.static.hf.space/inspect.html#url=https://huggingface.co/magnitudedev/Muse-Glimmer-1.5-30B-GGUF/blob/a0b873f58bfa56735dbf948ca50f84178e1c7754/IQ3_XXS/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf&ctx=32768&kv=q8_0%3Aq4_0) · [Use the standalone Python tool](https://github.com/paul-cch/which-gguf/releases/download/v1.11.0/which-gguf-device.pyz) · [Inspect all 432 full-file comparisons](tools/fit/)

**What if the cache fills your GPU?** For [Nanbeige 4.3 3B Q8_0 at 32K](https://paul-cch.github.io/which-gguf/coding-models/split/#pick=Nanbeige/Nanbeige4.3-3B-GGUF:Q8_0&all=1&ctx=32768&kv=f16&place=all&vram=8&memory=16), moving the F16 cache to RAM dropped the software Vulkan estimate from 8.65 to 3.26 GiB of VRAM. System RAM went from 1.09 to 6.59 GiB. [Try the same split with `--no-kv-offload`](https://paul-cch.github.io/which-gguf/coding-models/split/#pick=Nanbeige/Nanbeige4.3-3B-GGUF:Q8_0&all=1&ctx=32768&kv=f16&place=all&vram=8&memory=16&kvram=1) or [check your own GPU](tools/coding_gpu/). Attention runs on the CPU with this flag, which can slow generation.

**Glimmer 30B on a small GPU.** With 512 MiB kept free on a 4 GiB card, [27 layers fit the plan and 28 go over](https://paul-cch.github.io/which-gguf/glimmer-8gb/). Compare `-ngl` with `--n-cpu-ffn` across 1,320 software Vulkan plans for verycoololiver’s 8.05 GB file. [Check your own GPU](tools/glimmer/split/) with a 99 KB download.

**Working with 4 GiB of VRAM?** [Try Nanbeige 4.3 3B](https://paul-cch.github.io/which-gguf/nanbeige/) at 24K. The same Q4_K_M file needed 6,115 MiB of planned device memory with an F16 cache and 3,478 MiB with Q5_1. Our software Vulkan build left both large matrices in RAM. Check [all 46 settings on your own GPU](tools/nanbeige/) with `--gpu-layers 0..45`.

## What changes in practice?

- **Same filename, 2.31 GB apart.** [Compare both Puli 1.5 Q4_K_M files](https://paul-cch.github.io/which-gguf/loyal-puli-1-5/split/) or [test your own GPU](https://github.com/paul-cch/which-gguf/tree/puli-split-v1.0.0/tools/puli/split) before downloading either one. Our software Vulkan example fits 39 requested layers with Loyal’s file and 36 with ours.
- **A 1M-token lookup.** [Puli 1.5 found three codes](https://paul-cch.github.io/which-gguf/recall/) in 19 min 7 s on one A100. Try the same test with fresh codes. This was one synthetic lookup at each length. Powered by Loyal Puli 1.5 by [Loyal](https://loyal.ai).
- **Image input on a CPU.** [Try Neutrino-2 with the Inkling projector](https://paul-cch.github.io/which-gguf/neutrino-cpu/vision/). The 5.23 GB Trellis build read `583` from a picture of three digits. [Check the setup](tools/neutrino/vision/). Powered by Neutrino, Fermion Research.
- **Reading charts.** [Changing only Glimmer’s image encoder](https://paul-cch.github.io/which-gguf/muse-glimmer/?a=q8&b=bf16#answers) from BF16 to Q8 saved 1.80 GB and changed six of 100 answers. Inspect the charts and both replies.
- **A 4 GiB expert cache.** [Replay 256 tokens of a story or Python](https://paul-cch.github.io/which-gguf/moe/replay/#trace=inkling-map) with Inkling 2 Mini. The simulated hit rate changed from 89.56% to 85.54%. GPU speed remains unmeasured.

[Search all tools and guides](https://paul-cch.github.io/which-gguf/#guides) · [Model examples, commands and measurements](GUIDE.md)

## Method

The picker uses pinned GGUF headers and llama.cpp allocation plans. The 23 December snapshot covers 115 model names, 46,032 CPU plans and 46,032 Apple M3 plans. The GPU setting in the main grid compares CPU estimates against VRAM alone. For partial offload, use the [split calculator](https://paul-cch.github.io/which-gguf/moe/).

### Device check

[Check your own hardware](https://paul-cch.github.io/which-gguf/device/) with `llama-fit-params` before downloading the weights. [Setup and limits](GUIDE.md#device-check)

### Browser inspector

Local GGUFs stay on your machine. For a public URL the [inspector](https://paul-cch.github.io/which-gguf/inspect.html) asks before reading the header. [File limits and supported browsers](GUIDE.md#browser-inspector)

### Use the data

[Browse 51 tables](https://paul-cch.github.io/which-gguf/data/) and copy a DuckDB query, or [get the Parquet files on Hugging Face](https://huggingface.co/datasets/paulccg/which-gguf). Start with [64 CPU plans for a 16 GiB laptop](https://paul-cch.github.io/which-gguf/data/#example=laptop).

### Reproduce

[Rebuild the index](GUIDE.md#reproduce) · [See the method](GUIDE.md#method) · [Compare with real runs](GUIDE.md#six-checks-with-real-weights) · [Rebuild the coding comparison](GUIDE.md#coding-models-and-openevals)

<details>
<summary>More setup guides and checks</summary>

### Can I split a model between GPU and RAM?

[Try the Inkling example and compare expert cache sizes](GUIDE.md#can-i-split-a-model-between-gpu-and-ram)

### How many tokens fit in RAM?

[Allow for the prompt, reply and scoring buffers](GUIDE.md#how-many-tokens-fit-in-ram)

### Check a file before you download it

[Check shards, storage formats and duplicate files](GUIDE.md#check-a-file-before-you-download-it)

### Compare cache settings and image inputs

[Compare mixed caches, answer changes and vision files](GUIDE.md#compare-cache-settings-and-image-inputs)

### Run a specific model

[Choose a build or reuse an existing download](GUIDE.md#run-a-specific-model)

### Add image input

[Match a vision projector to a text model](GUIDE.md#add-image-input)

### Add multi-token prediction

[Find a compatible MTP file and measure the extra RAM](GUIDE.md#add-multi-token-prediction)

### Use the tools offline

[Get all twelve tools in one ZIP](GUIDE.md#use-the-tools-offline). Replay the Inkling examples or check a Nanbeige split without a network connection.

### Have a draft file already?

[Match a draft to a main file by name, URL or checksum](GUIDE.md#have-a-draft-file-already)

### How close are the two planners?

[See which 58 builds needed more RAM on Linux](GUIDE.md#how-close-are-the-two-planners)

### Link from a model card

[Copy a table or memory badge](GUIDE.md#link-from-a-model-card) · [See the two Qwen builds side by side](https://paulccg-which-gguf.static.hf.space/#repo=unsloth/Qwen3-4B-Instruct-2507-GGUF&quant=Q4_K_M&ctx=131072&kv=f16&device=cpu&pin=unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M&pin=unsloth/Qwen3.5-4B-GGUF:Q4_K_M&card=compare)

### Before you download a model

[Plan several splits with the local tool](GUIDE.md#before-you-download-a-model)

### Why the Host row can be short

[Account for mapped weights on the CPU](GUIDE.md#why-the-host-row-can-be-short)

### What the templates preserve

[Inspect the tensor shapes and metadata](GUIDE.md#what-the-templates-preserve)

### Offline MCP server

[Connect a local assistant to the same plans](GUIDE.md#offline-mcp-server)

### Agent skill

[Install the skill for Codex](GUIDE.md#agent-skill)

### Check the Hugging Face files

[Check the Space and dataset manifests](GUIDE.md#check-the-hugging-face-files)

### Six checks with real weights

[Compare planned buffers with peak memory](GUIDE.md#six-checks-with-real-weights)

### Coding models and OpenEvals

[Reproduce CPU plans, GPU splits and coding comparisons](GUIDE.md#coding-models-and-openevals)

</details>

## Contributing and reuse

[Report a mismatch or suggest a model](https://github.com/paul-cch/which-gguf/issues/new). Include a public file link, context, cache type, backend, llama.cpp build and the memory figure you compared. Omit private prompts, credentials and local paths.

Code is [MIT](LICENSE). The original numerical index is [CC0](data/LICENSE.md). The [speed measurements and comparisons](https://huggingface.co/datasets/paulccg/llama-bench-pairs#credit-and-reuse) are CC BY 4.0. Inter and IBM Plex Mono use the [SIL Open Font License](docs/fonts). See the [browser engine notices](docs/engine-licenses.txt) for llama.cpp, Emscripten and linked libraries. The original publishers retain their model terms. This repository distributes no weights.
