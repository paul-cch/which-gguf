# Which GGUF? User guide and reference

[Quick start](README.md) · [Pick a file](#find-a-file) · [Use the terminal](#command-line) · [Compare memory use](#method) · [Rebuild the index](#reproduce)

**Find a local LLM that fits your memory before you download it.** Pick your RAM, context length and KV cache. The picker shows which files fit, how much memory is left and the exact llama.cpp command to run.

[Open on Hugging Face](https://huggingface.co/spaces/paulccg/which-gguf) · [Check a file](https://paulccg-which-gguf.static.hf.space/inspect.html) · [Download the offline kit](https://github.com/paul-cch/which-gguf/releases/download/v1.11.0/which-gguf-offline.zip) · [Dataset](https://huggingface.co/datasets/paulccg/which-gguf)

[![Which GGUF showing a 6.47 GiB CPU plan for Qwen3.5-9B and a grid of file sizes and context windows](media/preview.png)](https://huggingface.co/spaces/paulccg/which-gguf)

Browse 2,185 GGUF builds, paste a Hugging Face file link or open a local GGUF. The picker downloads a small index. Your files stay on your machine.

| What are you trying to do? | Where to start |
| --- | --- |
| Find a model for your computer | [CPU and RAM](#find-a-file) · [Mac memory](https://paul-cch.github.io/which-gguf/mac/) · [GPU offload](#device-check) · [Split RAM and VRAM](https://paul-cch.github.io/which-gguf/moe/) · [Coding scores](https://paul-cch.github.io/which-gguf/coding-models/) |
| Check a big download | [Compare two files](https://paul-cch.github.io/which-gguf/gguf-diff/) · [Find duplicates](https://github.com/paul-cch/hf-gguf#do-i-have-the-same-gguf-twice) · [Reuse shards](https://paul-cch.github.io/which-gguf/identify/#reuse) · [Reuse a lookup table](https://paul-cch.github.io/which-gguf/reuse/) |
| Serve parallel chats | [Plan context per slot](https://paul-cch.github.io/which-gguf/context-length/slots/) · [Check the startup log](https://paul-cch.github.io/which-gguf/context-length/slots/#log) · [Compare four prompts](https://paul-cch.github.io/which-gguf/context-length/slots/#busy) |
| Fit more tokens | [Context length calculator](https://paul-cch.github.io/which-gguf/context-length/) · [Cache or weights](#why-check-the-context-window) · [Q8 keys or Q8 values](https://paul-cch.github.io/which-gguf/kv-cache/) · [2K vs 16K](https://paul-cch.github.io/which-gguf/kv-precision/) · [Try it live](https://huggingface.co/spaces/paulccg/kv-cache-lab) · [Test retrieval](https://paul-cch.github.io/which-gguf/recall/) |
| Try an image or a draft model | [Vision](#add-image-input) · [Multi-token prediction](#add-multi-token-prediction) · [Measure speed](https://paul-cch.github.io/which-gguf/mtp-speed/) |
| A coding agent keeps repeating itself | [Scan a Pi session or chat history](https://paul-cch.github.io/which-gguf/tool-calls/loops/) · [Pause repeated calls](https://paul-cch.github.io/which-gguf/tool-calls/loops/#guard) · [Check reasoning history](https://paul-cch.github.io/which-gguf/tool-calls/loops/#templates) |
| Check tool calls | [Replay a call in llama.cpp](https://paul-cch.github.io/which-gguf/tool-calls/) · [Inspect a local template](https://paul-cch.github.io/which-gguf/tool-calls/#model=dory&case=null) · [Test a running server](tools/tool_history#check-the-running-server) |
| Use the plans in another tool | [Python CLI](#command-line) · [MCP](#offline-mcp-server) · [Agent skill](#agent-skill) · [Data browser](https://paul-cch.github.io/which-gguf/data/) · [Parquet and SQL](#use-the-data) |

## Worked examples

**[Which coding model fits my GPU?](https://paul-cch.github.io/which-gguf/coding-models/split/)** Set separate limits for RAM and VRAM. Compare 74 GGUF builds by OpenEvals score, move layers between CPU and GPU and see which combinations fit. The 145,530 plans use software Vulkan. [Move the KV cache to RAM](https://paul-cch.github.io/which-gguf/coding-models/split/#pick=Nanbeige/Nanbeige4.3-3B-GGUF:Q8_0&all=1&ctx=32768&kv=f16&place=all&vram=8&memory=16&kvram=1) to see how much VRAM that frees up. [Check your own GPU](https://github.com/paul-cch/which-gguf/releases/tag/coding-fit-v1.2.0) without downloading the weights.

**[How much speed does CPU offload cost?](https://paul-cch.github.io/which-gguf/llama-bench/results/#k199.k200)** In [Khadim Hussain’s RTX 5090 tests](https://khadim.tech/llm-benchmarks), Qwen4 generated 197.37 tokens/s with no expert offload requested. Asking the CPU to handle experts from 12 layers brought that down to 106.57 tokens/s. Peak GPU use over the whole setting fell by 5,428 MiB. [Compare 1,661 pairs](https://paul-cch.github.io/which-gguf/llama-bench/results/) or try the same change with your own files.

**[Would Q8 speed up my Mac?](https://paul-cch.github.io/which-gguf/llama-bench/results/#matrix)** At 128K, three models ran faster with a Q8_0 cache and five ran slower in [tristanbes’s M5 Ultra measurements](https://huggingface.co/datasets/tristanbes/m5-ultra-llm-bench/tree/cb78e33292442f8f6f430dd3a3b9acdef4fe9707). The effect depended on the model. [See the method and get all six datasets’ credits](tools/llama_bench/pairs/).

**[How fast is my GGUF?](https://paul-cch.github.io/which-gguf/llama-bench/)** Open a `llama-bench` report to compare speed at different points in a chat. In our one-thread CPU example, SmolLM2 generated 47.82 tokens/s with an empty cache and 13.48 with 3,072 tokens already in it. The file stays in your browser. [Try a time budget for a coding task](https://paul-cch.github.io/which-gguf/llama-bench/#task=ISTA-DASLab%2FMuse-Glimmer-1.5-30B-GSQ-RCO-GGUF%3AIQ2_XS).

**[What KV cache did llama.cpp use?](https://paul-cch.github.io/which-gguf/coding-models/cache/)** The four Inkling 2 Mini builds all defaulted to F16 keys and values. At 262,144 tokens, the CPU planner reserved 8.80 GB for context with F16, 4.68 GB with Q8_0 and 2.48 GB with Q4_0. Check the log for your own run locally.

**[Three codes in a million tokens](https://paul-cch.github.io/which-gguf/recall/)**. Loyal Puli 1.5 found them in 19 min 7 s on one A100. The same text used 1,899,693 tokens on SmolLM2. [Try fresh codes](https://paul-cch.github.io/which-gguf/recall/#try), [count a prompt with llama.cpp](https://paul-cch.github.io/which-gguf/recall/#counter) or [download the offline kit](https://github.com/paul-cch/which-gguf/releases/download/three-codes-v1.0.0/three-codes.zip). Powered by Loyal Puli 1.5 by [Loyal](https://loyal.ai).

**[Which Neutrino-2 fits on a CPU?](https://paul-cch.github.io/which-gguf/neutrino-cpu/)** At 8K with F16 cache, llama.cpp estimated 5,639 MiB for [5.23 GB Trellis](https://huggingface.co/paulccg/Neutrino-2-Trellis) and 18,430 MiB for [18.65 GB Q5_0](https://huggingface.co/paulccg/Neutrino-2-GGUF). Trellis needs the [custom Linux build](https://github.com/paul-cch/which-gguf/releases/tag/neutrino-cpu-v1.0.0). Q5_0 works with stock llama.cpp. On a short prompt, Trellis decoded at [2.24 tokens/s with the AVX2 patch and 0.18 without it](https://paul-cch.github.io/which-gguf/neutrino-cpu/#speed) on four Linux CPU threads. [Plan GPU offload](https://paul-cch.github.io/which-gguf/neutrino-2/) · [Fix blank replies](https://paul-cch.github.io/which-gguf/neutrino-2/#empty). Powered by Neutrino, Fermion Research.

**[Can Neutrino-2 read an image?](https://paul-cch.github.io/which-gguf/neutrino-cpu/vision/)** The 5.23 GB Trellis GGUF worked with the original 346 MB Inkling 2 Mini Q8_0 projector. It matched 16 of 16 simple pictures on a Linux CPU. [Use a local PNG or JPEG](tools/neutrino/vision/) or [compare all 20 responses](https://paul-cch.github.io/which-gguf/neutrino-cpu/vision/#compare). Powered by Neutrino, Fermion Research.

**[Try a smaller KV cache in your browser](https://huggingface.co/spaces/paulccg/kv-cache-lab)**. What did the goalkeeper watch rise into the air? With SmolLM2 and Q4_K_M weights, F16 and Q8 favor “ball”. Q4 favors “crowd”. [Try the sentence](https://paulccg-kv-cache-lab.static.hf.space/index.html#n=30&w=q4), browse 64 saved examples or score your own text locally.

**[How much does a smaller KV cache change?](https://paul-cch.github.io/which-gguf/kv-precision/#model=qwen4&cache=q8&ctx=16384)** At 16K, Qwen4 got 2,448 of 4,092 next tokens right with either Q8 or F16. It changed 193 predictions, gaining 44 correct ones and losing 44. Compare Qwen4 and Muse Glimmer on four passages at 2K and 16K, or [save the offline viewer](https://github.com/paul-cch/which-gguf/releases/tag/kv-precision-v1.0.0).

**[Q8 keys or Q8 values?](https://paul-cch.github.io/which-gguf/kv-choices/#model=mixed-qwen4&cache=pair&with=mixed-glimmer)** We moved Q8 from keys to values, leaving the other side at Q4. Qwen4 lost 19 correct answers on 1,267 short questions and used 2.50 MiB less KV memory. Glimmer gained eight at the same KV size. [See all 14 builds](tools/cache_study/choices-mixed.md) or [try your own GGUF](tools/cache_study/kv-choices.md).

**[100 answers changed. The score stayed the same.](https://paul-cch.github.io/which-gguf/kv-choices/batch/)** On 1,267 WinoGrande questions, Qwen4 got 903 right with F16 and 903 with Q4 cache when we scored one sentence at a time. In batches of up to eight, Q4 got 17 fewer right. [Compare the two layouts offline](https://github.com/paul-cch/which-gguf/releases/tag/qwen4-batching-v1.0.0). [Compare 14 GGUF builds](https://paul-cch.github.io/which-gguf/kv-choices/#model=qwen3-06-q4&cache=q4) on the same questions. Q8 changed fewer answers than Q4 on all 14 builds.

**[Can I reuse my GGUF table?](https://paul-cch.github.io/which-gguf/reuse/)** Switch Unsloth’s DeepSeek Flash 1214 from `UD-IQ2_XXS` to `UD-Q2_K_XL` and **skip 135.17 GB**. Part 6 of the first build contains the same table as part 7 of the second. Check 1,054 ways to switch DeepSeek or Qwen4 builds, verify a local file and copy the `--ple` command. [Same size, different tensor](https://paul-cch.github.io/which-gguf/reuse/#from=qwen4/unsloth/UD-IQ2_XXS&to=qwen4/AtomicChat/AD-Q4-Quality) · [Offline tools](https://github.com/paul-cch/which-gguf/releases/tag/gguf-reuse-v1.0.0) · [How we checked](https://github.com/paul-cch/which-gguf/tree/main/tools/table_reuse)

**[What fits on a 16, 24 or 32 GiB Mac?](https://paul-cch.github.io/which-gguf/mac/)** At 32K with an F16 cache, **59 model names fit the 16 GiB budget, 85 fit 24 GiB and 95 fit 32 GiB**. These Apple M3 plans leave 4 GiB free and use files labelled 4-bit or higher. At 16 GiB, [switching to Q8_0](https://paul-cch.github.io/which-gguf/mac/#memory=16&reserve=4&ctx=32768&kv=f16&bits=4&tab=cache) brings four more models within budget, including Qwen3-14B. [Method and commands](tools/metal/) · [Offline comparison](https://github.com/paul-cch/which-gguf/releases/download/v1.8.0/mac.html) [Try NemoChonk on a 32 GiB Mac](https://paulccg-which-gguf.static.hf.space/#device=mac&memory=32&reserve=4&ctx=32768&kv=q8_0&repo=unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF&quant=UD-IQ2_XXS).

**[How much VRAM does `-ncmoe` save?](https://paul-cch.github.io/which-gguf/moe/layers/)** In 33 of 55 Qwen4 builds, every routed expert was already on the host with our software Vulkan driver. Select a block to see where each tensor starts. [Compare your GPU](tools/moe/experts.md) · [47,355 plans](data/qwen4_expert_layers.parquet)

With the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli), install the [community extension](https://github.com/paul-cch/hf-gguf) and check your machine in two commands.

```sh
hf extensions install paul-cch/hf-gguf
hf gguf
```

It reads your RAM locally and downloads a small index. Use `hf gguf --cached` to see which complete models you already have. Use `hf gguf --keep-free 20` to check which downloads would leave at least 20 GiB free on the Hugging Face cache drive. The check never downloads weights.

Changing Qwen4 or DeepSeek 1214 builds? Run `hf gguf switch --cached` to look for reusable tables. To check a standalone file, run `hf gguf switch --file ./table.gguf --prove`. Both checks work offline with [extension 1.8.0](https://github.com/paul-cch/hf-gguf/releases/tag/v1.8.0).

## Can I split a model between GPU and RAM?

**[Try the MoE calculator](https://paul-cch.github.io/which-gguf/moe/)**. With 7 GiB of VRAM and 20 GiB of system RAM available, 296 of 614 mixture-of-experts builds fit both budgets at 32K with an F16 KV cache. That covers 22 model names. The estimates use one software Vulkan device. [Check your own GPU](#device-check) before downloading.

For Inkling 2 Mini UD-IQ4_XS, a 4 GiB expert cache request uses **6.01 GiB of VRAM and 14.08 GiB of RAM**. The next step, 5 GiB, goes 5.23 MiB over the VRAM budget. The expert weights stay in system RAM. The GPU cache holds extra copies. [Test your hardware with the same model](https://paul-cch.github.io/which-gguf/device/#inkling).

**[How much traffic does that cache save?](https://paul-cch.github.io/which-gguf/moe/replay/#trace=inkling-map)** With a 4 GiB cache, Inkling’s CPU route gave an estimated 43.11 GiB of expert uploads on 256 story tokens and 60.15 GiB on 256 tokens of Python. [Replay a private llama.cpp trace](https://paul-cch.github.io/which-gguf/moe/replay/#capture) or [compare six examples offline](https://github.com/paul-cch/which-gguf/releases/tag/moe-replay-v1.0.0). The [cache simulator](https://paul-cch.github.io/which-gguf/moe/replay/) can also [read a log on your machine](https://paul-cch.github.io/which-gguf/moe/replay/#logs).

```sh
hf gguf moe --vram 7 --ram 20 -c 32k
hf gguf moe unsloth/Inkling-2-Mini-GGUF:UD-IQ4_XS --vram 7 --ram 20 -c 32k --json
```

Enter available memory after reserves. Paste a public link to any shard or search by name. Use `--cache 5120` to check a 5 GiB request. Auto picks the largest tested request that fits without a cache warning. The same arguments work with `which-gguf-moe` and the [offline Python bundle](https://github.com/paul-cch/which-gguf/releases/download/v1.8.0/which-gguf-moe.pyz).

[Compare 32K and 64K on three models](tools/moe/) · [Get the offline HTML](https://github.com/paul-cch/which-gguf/releases/download/v1.11.0/moe.html) · [Query the Parquet table](https://huggingface.co/datasets/paulccg/which-gguf/viewer/moe_plans/train)

## How many tokens fit in RAM?

[Open the context length calculator](https://paul-cch.github.io/which-gguf/context-length/) or paste a Hugging Face file link into the command below. It checks every 256-token step from 2,048 up to the smaller of the file’s limit and 262,144 tokens. You can compare up to nine combinations of key and value formats without downloading weights.

```sh
hf gguf context unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-IQ3_XXS -m 16 --reserve 3
```

On that 16 GiB budget, switching from F16 to Q8 keys and Q4 values lifts the longest planned chat window from **51,968 to 133,376 tokens**. This includes the reply. A smaller cache can change the answers. Leave room for your OS, the runtime and other apps.

The stock llama.cpp b13638 scorer exceeds the same budget even at 2,048 tokens. It keeps a copy of the scores for half a window. On a much smaller model, SmolLM2-135M at 8,192 tokens, we tested a change that scores each batch as it arrives. Median peak RAM fell from 1,222 MiB to 467 MiB. Both builds reported 22.3733 perplexity on one chunk. [Compare the 45 readings](https://paul-cch.github.io/which-gguf/context-length/#measured-scoring) · [Reproduce the experiment](tools/cache_study/scoring.md).

**[Download the offline Python calculator](https://github.com/paul-cch/which-gguf/releases/download/v1.8.0/which-gguf-context.pyz)** and run it with Python 3.10 or later. The single file includes both indexes and needs no packages. The [source](which_gguf_context.py) and [build script](tools/context_bundle.py) are in this repository.

```sh
model=unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-IQ3_XXS
python3 which-gguf-context.pyz "$model" -m 16 --kv q8_0:q4_0 --context 6321
python3 which-gguf-context.pyz "$model" -m 20 --mode batch --kv q8_0:q4_0 --json
python3 which-gguf-context.pyz "$model" -m 16 --csv > glimmer-chat.csv
```

The first request rounds up to 6,400 tokens. The second includes the output batch and copied scores for one chunk with llama-perplexity b13638. The last exports every supported length and cache pair. Use `--mode library` for the model picker’s buffer accounting. [Method, limits and replication](tools/cache_study/contexts.md) · [Native plans](data/context_grid.parquet) · [18 real launches](data/context-loaded.csv).

## How much context does each server slot get?

With `-c 8192`, llama-server b13638 started four slots sharing 8,192 positions. Adding `-np 4` gave each chat its own 2,048. Use `-c 32768 -np 4 --no-kv-unified` for four independent 8K windows if the model and memory allow it. [Calculate the flags or read your startup log](https://paul-cch.github.io/which-gguf/context-length/slots/).

We also [sent four prompts together](https://paul-cch.github.io/which-gguf/context-length/slots/#busy) at `-c 1024`. Each had 248 input tokens and asked for 16 more. With four separate slots, every reply stopped at eight. With automatic slots, all four replies finished. The server paused one request and recomputed 255 tokens. We used SmolLM2 on CPU with context shifting off. [Offline calculator, commands and measurements](https://github.com/paul-cch/which-gguf/releases/tag/server-slots-v1.0.0).

## Why check the context window?

The smaller of these two downloads needs three times the memory at 128K tokens. Both files use `Q4_K_M` weights. With an F16 cache, Qwen3 reserves 18 GiB for context state alone. Qwen3.5 reserves 4.05 GiB.

| Unsloth GGUF | Disk | 8K | 32K | 128K |
|---|---:|---:|---:|---:|
| Qwen3-4B-Instruct-2507 | 2.33 | 3.53 | 6.91 | **20.43** |
| Qwen3.5-4B | 2.55 | 2.97 | 3.72 | **6.75** |

Sizes are in GiB. Context columns show planned CPU buffers. [Compare these files](https://paulccg-which-gguf.static.hf.space/#repo=unsloth/Qwen3-4B-Instruct-2507-GGUF&quant=Q4_K_M&ctx=131072&memory=16&reserve=3&kv=f16&device=cpu&pin=unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M&pin=unsloth/Qwen3.5-4B-GGUF:Q4_K_M), then change the cache to Q8. The same two plans drop to 12.00 and 4.87 GiB. Compressed caches can affect quality and require backend support.

**[Q8 KV cache or Q3 weights?](https://paul-cch.github.io/which-gguf/cache-vs-weights/)** Across 56 matched model pairs, changing the cache saved more memory in 7 cases at 8K tokens and 42 at 128K. Explore each pair in the interactive guide, [download all 392 comparisons](docs/cache-vs-weights/pairs.csv), or reproduce them with `python3 tools/compare_cache.py`.

**[Why two Qwen4 Q8_0 downloads differ by 10 GiB](https://paul-cch.github.io/which-gguf/qwen4-gguf-sizes/)**. A single embedding table accounts for 93% of the gap. Compare storage formats, split files and CPU plans across four publishers. [Browse all four publishers on the Hub](https://huggingface.co/collections/paulccg/qwen4-35b-a3b-gguf-sizes-across-four-publishers-6b2b257e38ca2fa26b12442f).

## Check one model at several context sizes

[Quick check](https://paul-cch.github.io/which-gguf/quick/) keeps one GGUF fixed while you compare F16, Q8_0 and Q4_0 caches from 2K to 256K. Choose **Compare F16, Q8 and Q4** under a CPU or Mac result in the main picker. The link keeps your build, revision, context, memory and reserve. It leaves out other models you pinned.

For Qwen3 4B Instruct 2507 Q4_K_M with 13 GiB available, the largest listed CPU plans that fit are 64K, 128K and 256K respectively. Click any cell to see the remaining memory or overrun. **Details** lists the files and shows how much memory goes to each buffer. This checks memory only. [A smaller cache may change the output](https://paul-cch.github.io/which-gguf/kv-choices/).

To share [that 128K Q8 estimate](https://paul-cch.github.io/which-gguf/quick/#repo=unsloth/Qwen3-4B-Instruct-2507-GGUF&quant=Q4_K_M&ctx=131072&memory=16&reserve=3&kv=q8_0&device=cpu&rev=a06e946bb6b655725eafa393f4a9745d460374c9), choose **Share → Copy Markdown** for a model card or **Save PNG** for a picture. The shared link and the picture disclose your RAM and reserve. [Compare the two Neutrino-2 files](tools/quick/#compare-the-two-neutrino-2-files) to see how the runtime affects your choice.

[Download a standalone HTML copy](https://github.com/paul-cch/which-gguf/releases/download/gguf-quick-v1.1.0/gguf-quick.html) · [Install the Chromium popup](tools/quick/#browser-popup) · [Embed the table](tools/quick/#share-a-plan)

## Check a file before you download it

[**Open a model from Hugging Face in one click.**](https://paul-cch.github.io/which-gguf/#shortcut) Set your memory and context, then drag **Will it fit?** to the bookmarks bar. Use it on a public Hugging Face model card or GGUF file. A link to a shard selects the whole build. The picker flags unlisted revisions and lets you open the inspector. [Try it with Glimmer on 16 GiB](https://paul-cch.github.io/which-gguf/#memory=16&reserve=3&ctx=8192&kv=q8_0&open=meta-models%2FMuse-Glimmer-1.5-30B).

The bookmark reads the page address and drops query parameters and fragments. The model path and your settings go after the `#` in the link. They stay out of the web request. The picker loads the same public index for every model.

<details>
<summary>Shards, tensor types, drafts and prompt templates</summary>

**[Do I have the same model twice?](https://github.com/paul-cch/hf-gguf#do-i-have-the-same-gguf-twice)** Run `hf gguf scan --hub --ollama` to check both caches. Add `--verify` to compare matching sizes by SHA-256. Hard links count once. The scan never deletes or uploads files.

**[Is my agent stuck in a loop?](https://paul-cch.github.io/which-gguf/tool-calls/loops/)** Open a Pi session or Chat Completions history to see where consecutive tool calls repeat. The [Pi extension](https://paul-cch.github.io/which-gguf/tool-calls/loops/#guard) allows three matching turns and blocks the fourth. In a separate [test of 20 templates](https://paul-cch.github.io/which-gguf/tool-calls/loops/#templates), Neutrino 2 and NemoChonk kept all three earlier reasoning labels even with `--no-reasoning-preserve`. We checked prompt formatting on llama.cpp b13638. [Offline checker, scripts and results](https://github.com/paul-cch/which-gguf/releases/tag/tool-loops-v1.0.0).

**[Why did `null` come back as `"None"`?](https://paul-cch.github.io/which-gguf/tool-calls/)** We asked Qwen3.5-0.8B to repeat 22 tool calls. The original template preserved 19 calls and a one-line override preserved 21. Both Q3_K_M and Q4_K_M gave the same answers. Check your GGUF locally, try a JSON value or [run the offline checker](https://github.com/paul-cch/which-gguf/releases/tag/tool-calls-v1.0.0).

**[Does your Cascade 3 GGUF add an extra token?](https://paul-cch.github.io/which-gguf/cascade-3/)** All 127 builds we checked put `<s>` before the first message. With [NVIDIA’s launch option](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/discussions/17#6b2c487841bdb9e44b5883d4), all 4,572 prompt checks matched. [Check your file offline](https://github.com/paul-cch/which-gguf/releases/tag/cascade-v1.0) or [see why Q6_K saves only 32 MB over Q8_0](https://paul-cch.github.io/which-gguf/cascade-3/#compare).

**[What changes between two GGUFs?](https://paul-cch.github.io/which-gguf/gguf-diff/)** The Q8 download of Unsloth’s NemoChonk Nano adds 4.64 GB. All of it comes from 394 tensors switching from Q8_0 to BF16. The routed experts use MXFP4 in both files. Compare 2,185 builds, open a public Hugging Face URL or [check two files offline](https://github.com/paul-cch/which-gguf/releases/download/gguf-diff-v1.1/gguf-diff.html).

Have the first build already? [Check which parts of the second you need](https://paul-cch.github.io/which-gguf/gguf-diff/#a=unsloth%2FDeepSeek-V4.1-Flash-1214-GGUF%3AUD-IQ1_S&b=unsloth%2FDeepSeek-V4.1-Flash-1214-GGUF%3AUD-IQ1_M) or use [hf gguf 1.3](https://github.com/paul-cch/hf-gguf#what-changed-between-these-two-ggufs). The last 110.60 GB file in these two DeepSeek builds has the same SHA-256 digest.

```sh
hf gguf diff unsloth/DeepSeek-V4.1-Flash-1214-GGUF:UD-IQ1_S UD-IQ1_M
```

**[How fast are quantized experts?](https://paul-cch.github.io/which-gguf/expert-cpu/)** Six active expert matrices used 30.41 MB in both IQ3_S and Q3_K. IQ3_S took 2.39 to 3.12 times as much CPU time in two synthetic tests on one AVX2 thread. Compare nine formats or [run the offline Linux test](https://github.com/paul-cch/which-gguf/releases/tag/expert-cpu-v1.0) without downloading any model weights.

**[Can I keep a shard when I change publishers?](https://paul-cch.github.io/which-gguf/identify/#reuse?repo=nokeepai%2FQwen4-35B-A3B-Unbound-GGUF%4079bb72667c8003422afb3da0b9c465a890a9ad2a&have=IQ2_M-Paired%2FQwen4-35B-A3B-Unbound-IQ2_M-Paired-00001-of-00002.gguf&want=UD-Q4_K_M%2FQwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf&target=unsloth%2FQwen4-35B-A3B-GGUF%403260a77d6f04ad2a5b227b1915b6a1d148140fad)** The second file of Nokeep’s Qwen4 Unbound IQ2_M-Paired has the same size and SHA-256 as the second file of Unsloth’s UD-Q4_K_M. That leaves 23.66 GB of the 35.18 GB target to download if your copy passes verification. [Find other matches](https://paul-cch.github.io/which-gguf/identify/#reuse) or [use the offline checker](https://github.com/paul-cch/which-gguf/releases/tag/gguf-id-v1.1).

**[Which GGUF is this file or Ollama ID?](https://huggingface.co/spaces/paulccg/ollama-gguf-finder)** Drop a file into GGUF ID or paste an ID from `ollama list`. The check runs locally. If you’re switching quantization, [compare the two downloads](https://paul-cch.github.io/which-gguf/identify/#reuse?repo=unsloth%2FDeepSeek-V4.1-Flash-1214-GGUF%40d84dcdef7b153330554f89c54070152486b12b8f&have=Q8_0%2FDeepSeek-V4.1-Flash-1214-Q8_0-00001-of-00009.gguf&want=UD-Q8_K_XL%2FDeepSeek-V4.1-Flash-1214-UD-Q8_K_XL-00001-of-00009.gguf) first. Two DeepSeek V4.1 Flash builds share eight of nine files, totalling 305.62 GB. The [MXFP8 table in UD-Q8_K_XL](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/blob/d84dcdef7b153330554f89c54070152486b12b8f/engram/README.md#mxfp8-note) needs a replacement for stock llama.cpp.

**[Can I reuse Unsloth’s 110.60 GB IQ4_NL file?](https://paul-cch.github.io/which-gguf/coding-models/#memory=256&reserve=10&q=DeepSeek+GSQ&table=standalone)** Yes, on three ISTA-DASLab DeepSeek V4.1 Flash 1214 builds. The standalone file and part 5 of UD-IQ1_S and UD-IQ1_M contain the same tensor data as ISTA’s table. Keep your file in place. The command checks its SHA-256 before it downloads the five main parts. [Check one copy against all three hashes](https://github.com/paul-cch/which-gguf/blob/main/tools/deepseek/iq4-reuse.md).

**[Which DeepSeek V4.1 Flash file can I skip?](https://paul-cch.github.io/which-gguf/deepseek-v4-1-flash/)** Keep eight parts of [Unsloth’s 1214 Q4 build](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/d84dcdef7b153330554f89c54070152486b12b8f/UD-Q4_K_XL). Replace the Q8_0 lookup table with IQ4_NL and the download drops from 506.85 to 408.54 GB. Our [experimental 43.01 GB table](https://huggingface.co/paulccg/DeepSeek-V4.1-Flash-1214-Engram-PTQ1_0-GGUF) brings it down to [340.96 GB](https://paul-cch.github.io/which-gguf/deepseek-v4-1-flash/#build=UD-Q4_K_XL&table=PTQ1_0&ctx=32768&kv=f16&have=0). Both options lose precision. The calculator shows which tables fit after you set aside free disk space.

[Download 1,584 CPU plans for 11 builds and six tables](https://github.com/paul-cch/which-gguf/releases/download/deepseek-v1.1/deepseek-1214.csv) · [Reproduce the measurements](https://github.com/paul-cch/which-gguf/blob/main/tools/deepseek/replay.md)

**[Which coding model fits my RAM?](https://paul-cch.github.io/which-gguf/coding-models/)** Compare 74 GGUF builds by [OpenEvals](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard) score and planned CPU memory. With 3 GiB kept free at 32K and F16, [19 fit on a 16 GiB machine](https://paul-cch.github.io/which-gguf/coding-models/#memory=16) and [42 fit on a 32 GiB machine](https://paul-cch.github.io/which-gguf/coding-models/#memory=32). The scores come from separate GPU runs. You can [require a grade on all 201 tasks](https://paul-cch.github.io/which-gguf/coding-models/#coverage=complete) or [compare the same eight builds across four benchmarks](https://paul-cch.github.io/which-gguf/coding-models/#metric=tb41&common=1).

**[Which Glimmer fits 16 GiB?](https://paul-cch.github.io/which-gguf/coding-models/#memory=16&reserve=3&pair=ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF:IQ3_XXS)** With 32K context and F16 cache, ISTA’s IQ3_XXS needs 12.36 GiB on CPU. IQ2_XS needs 10.84 GiB. The larger file led by 0.15 points on the OpenEvals board. On tasks both runs graded, the smaller file led by 0.14. The 95% interval includes zero, so either order is plausible. You can compare memory, hardware and task counts for all 54 pairs.

**[Does this GGUF include MTP?](https://paul-cch.github.io/which-gguf/mtp/)** Check a file before trying speculative decoding. Of 2,185 builds, 169 include prediction weights and 199 more pair with a separate draft. [Qwen3.5 0.8B Q8_0](https://paul-cch.github.io/which-gguf/mtp/#repo=ggml-org/Qwen3.5-0.8B-GGUF&quant=Q8_0) has the block, while [Q4_0](https://paul-cch.github.io/which-gguf/mtp/#repo=ggml-org/Qwen3.5-0.8B-GGUF&quant=Q4_0) leaves it out. Get the exact llama-server command and [test the speed on your own CPU](https://github.com/paul-cch/which-gguf/blob/main/tools/mtp/benchmark.md).

**[Does MTP speed up llama.cpp?](https://paul-cch.github.io/which-gguf/mtp-speed/)** On Loyal 6GB, a two-token draft sped up a list of powers of two by 17.9% and slowed down a library notice by 23.3%. The output tokens matched in both cases. Explore [100 timed CPU requests](tools/mtp/benchmark.md#loyal-6gb-results) or [open your own timings offline](https://github.com/paul-cch/which-gguf/releases/tag/mtp-speed-v1.0).

</details>

## Compare cache settings and image inputs

<details>
<summary>Cache precision, prediction quality and vision</summary>

**[Q8 keys or Q8 values?](https://paul-cch.github.io/which-gguf/kv-cache/)** On Qwen2.5 0.5B Instruct, Q8 keys and Q4 values gave a perplexity of 12.53. Swapping them raised it to 114.87. Both used 10.50 MiB of context memory. On [Glimmer 30B and compact Qwen4 35B](https://paul-cch.github.io/which-gguf/kv-cache/#large), the same swap moved perplexity by less than 0.1% at 2K context. [Compare the six small models](https://paul-cch.github.io/which-gguf/kv-cache/#six) or [check your own GGUF](https://paul-cch.github.io/which-gguf/kv-cache/#budget).

**[What changes when you compress the KV cache?](https://paul-cch.github.io/which-gguf/cache-vs-weights/#quality)** In 172,032 next-token predictions, Q8 stayed closest to the F16 cache on all six small models. With Q4 cache the top choice changed 63.9% of the time on Qwen2.5 0.5B and 6.5% on Qwen3.5 0.8B. [Compare the trade-off at your RAM budget](https://paul-cch.github.io/which-gguf/cache-vs-weights/?test=Qwen2.5-0.5B-Instruct&free=50&prefix=all#quality-panel).

**[How much RAM does image input add?](https://paulccg-which-gguf.static.hf.space/vision.html)** A 469 MiB Qwen4 vision file adds 717 MiB to the CPU plan at the default image size. Compare files, change the image budget and copy the command for both downloads.

**[What changes when the vision file shrinks by 117 MiB?](https://paul-cch.github.io/which-gguf/qwen4-vision/)** Qwen4 gave the same answer with both Q8 projectors on 94 of 100 chart questions. [Inspect all 300 scores](https://paul-cch.github.io/which-gguf/qwen4-vision/#answers), then explore 3,992 image tokens on the map.

</details>

## Run a specific model

<details>
<summary>Dory, Mistral, Glimmer, Qwen4, Pack of Pups, Loyal 6GB and Puli</summary>

**[How much RAM do four Nemotron Dory 2.0 loops need?](https://huggingface.co/spaces/paulccg/nemotron-dory2-gguf)** At 128K, the same Q4_K_M goes from 10.40 GiB to 5.90 GiB of planned CPU memory when you keep only the last loop’s F16 cache. This can change the answers. Compare 57 downloads, identify your file locally or [get the Linux CPU kit and offline calculator](https://github.com/paul-cch/which-gguf/releases/tag/dory-v1.1). [See the six server checks](tools/dory/#full-file-checks) or [compare the 2.49 GB Last Loop file on WikiText-2](tools/dory/last_loop/perplexity.md). [Compare the two modes](https://paul-cch.github.io/which-gguf/nemotron-dory-2/) or [inspect 510 predictions](https://huggingface.co/paulccg/Nemotron-Dory2.0-4B-Last-Loop-GGUF#short-text-test).

**[Can Mistral 5 Nano see your tools?](https://huggingface.co/spaces/paulccg/mistral-5-nano-gguf-check)** Seven of 31 GGUF builds left out the weather function. Check your file locally, get the 4,959-byte template and [plan RAM up to 1M tokens](https://paul-cch.github.io/which-gguf/mistral-5-nano/#memory).

**[Add images to Nano with a 1 GiB download](https://huggingface.co/paulccg/NemoChonk-Nano-95B-A7B-Preview-mmproj-GGUF)**. At a 256-token image limit, the mixed projector saves 719 MiB of planned CPU memory over Q8_0. Q8_0 stayed closer to BF16 on all 28 images. [Compare the image features and total memory](https://paul-cch.github.io/which-gguf/mistral-5-nano/?build=unsloth%2FUD-IQ2_XXS&ctx=4096&kv=f16&vision=7&cap=256#images) or [download the offline checker](https://github.com/paul-cch/which-gguf/releases/tag/nemo-v1.1). We haven’t tested generated answers with this projector.

**[How much RAM does Muse Glimmer 1.5 need?](https://paul-cch.github.io/which-gguf/muse-glimmer/)** At 256K context, Glimmer’s KV cache takes 3.34 GiB in F16 and 1.36 GiB with Q8 keys and Q4 values. Compare 59 text files up to 1M context, add DFlash-2 or [plan GPU offload locally](tools/glimmer/memory.md#try-your-actual-gpu-backend).

**[Does Q8 vision change Glimmer’s answers?](https://paul-cch.github.io/which-gguf/muse-glimmer/?a=q8&b=bf16#answers)** Switching from BF16 to Q8_0 saved 1.80 GB and changed six of 100 chart answers. Two correct answers became wrong. Q4_K_M changed ten answers and kept the same exact score as BF16. [Compare six vision files](tools/glimmer/unsloth.md), [get Compact or Wide](https://huggingface.co/paulccg/Muse-Glimmer-1.5-30B-mmproj-GGUF) or [save the calculator offline](https://github.com/paul-cch/which-gguf/releases/download/glimmer-v1.2/muse-glimmer.html).

**[Can a 16 GiB computer run Pack of Pups?](https://paul-cch.github.io/which-gguf/pack-of-pups/)** On six short requests at 2K context, the [16.00 GB IQ2_XS Mix](https://huggingface.co/paulccg/Pack-of-Pups-IQ2_XS-GGUF) peaked at 11.48 GiB and Q2_K at 13.63 GiB. Longer chats can use more RAM. Compare 144 CPU plans and see where the two files disagreed on 4,096 predictions.

**[Run Loyal 6GB without patching llama.cpp](https://paul-cch.github.io/which-gguf/loyal-6gb/)**. Download the [6.16 GB TQ1_0 GGUF](https://huggingface.co/paulccg/Loyal-6GB-TQ1_0-GGUF) or convert the original locally in your browser. A short chat used 6.30 GiB of RAM on a Linux CPU. The [experimental MTP version](https://huggingface.co/paulccg/Loyal-6GB-MTP-GGUF) shares vocabulary weights. [Add it with a 239 MB download](https://paul-cch.github.io/which-gguf/loyal-6gb/#mtp).

**[Why did a smaller Qwen4 file use more RAM?](https://paul-cch.github.io/which-gguf/qwen4-ple/answers/)** Switching from IQ4_NL to Q1_0 saved 8.05 GiB on disk. Peak RAM rose by 214 MiB in our Linux CPU test. With [on-demand loading](https://paul-cch.github.io/which-gguf/qwen4-ple/answers/#from=q1&to=q1-on), the Q1_0 peak fell by 572 MiB and all 1,267 scores stayed the same. [Compare four tables on CPU, Apple M3 and software Vulkan](https://paul-cch.github.io/which-gguf/qwen4-ple/) or [check your own machine](https://github.com/paul-cch/which-gguf/releases/tag/qwen4-ple-fit-v1.0.0) without downloading weights.

**[Qwen4-35B-A3B in 15.23 GiB on disk](https://paul-cch.github.io/which-gguf/qwen4-engram/)** with a smaller lookup table. Compare 4,096 predictions per version, check CPU memory and get the command for [the smaller files](https://huggingface.co/paulccg/Qwen4-35B-A3B-Engram-GGUF). You can reuse Unsloth’s UD-IQ2_XXS or UD-Q3_K_XL first file.

**[Compare six Puli files across RAM and VRAM](https://paul-cch.github.io/which-gguf/loyal-puli-1-5/split/)**. The two Puli 1.5 Q4_K_M files use different formats for 288 tensors. With 11 GiB of usable VRAM and 13 GiB of usable RAM at 32K with F16, our software Vulkan test fit 39 requested layers for the smaller file and 36 for the larger. [Use the local checker](tools/puli/split/) to test your backend before downloading weights.

**[Run Loyal’s 7.60 GB Puli 1.5 GGUF on Linux](https://paul-cch.github.io/which-gguf/loyal-puli-1-5/#layout=TQ1_G&ctx=4096)**. The [AVX2 kit](https://github.com/paul-cch/which-gguf/tree/puli-tq1g-v1.0.0/tools/puli/ternary) includes Loyal’s llama.cpp patch, chat and a local API. [Check your CPU and RAM](https://paul-cch.github.io/which-gguf/loyal-puli-1-5/#layout=TQ1_G&run=plan) with a 9.8 MB download. If you have the TQ1_G file, use it in place. [See the CPU results](https://paul-cch.github.io/which-gguf/loyal-puli-1-5/#tested-tq). Powered by Loyal Puli 1.5 by [Loyal](https://loyal.ai).

**[Run Puli 1.5 on an AVX2 Linux CPU](https://paul-cch.github.io/which-gguf/loyal-puli-1-5/)**. Keep your 6.98 GB download, including [Loyal’s Mac update](puli-cpu/). Compact mode reads the packed weights in place. [Try the notebook](puli-cpu/quickstart-1.5.ipynb) or [compare the two Q4_K_M files](tools/puli/#puli-15). Loyal’s 16.94 GB release and our 19.25 GB conversion have the same filename. We tested [eight short prompts](data/puli-1.5-batch.json) on our conversion. It got seven right and missed a copying instruction. [Run the packed files directly](https://github.com/paul-cch/which-gguf/tree/puli-cpu-v0.3.1/puli-cpu) or [get the mixed Q4_K_M GGUF](https://huggingface.co/paulccg/Loyal-Puli-1.5-30B-GGUF).

**[Why does Puli 1.5 say 131K when Glimmer says 1M?](tools/puli/context/)** The configuration files match byte for byte. On a 157-token prompt, `--max-tokens 512` reduces the packed CUDA runner’s full-attention cache from 13 GiB to 8.49 MiB. [Try your own token counts](https://paul-cch.github.io/which-gguf/loyal-puli-1-5/#cuda). We checked those tensor shapes on CPU.

**[Can Puli use 500K or 1M tokens?](https://paul-cch.github.io/which-gguf/recall/#results)** The original packed checkpoint returned all three codes in order on one lookup at each length. PyTorch allocation peaked at 14.582 GB at 500K and 21.242 GB at 1M. The advertised window stays at 131,072. [See the method and timings](https://github.com/paul-cch/which-gguf/blob/three-codes-v1.0.0/tools/puli/context/long.md).

Powered by Loyal Puli 1.5 by [Loyal](https://loyal.ai) with the original weights. The mixed Q4_K_M conversion is based on Loyal Puli 1.5 by [Loyal](https://loyal.ai).

**[Run Loyal Puli 30B on a Linux CPU](puli-cpu/)** with the original 7.00 GB checkpoint or the [8.51 GB memory-mapped download](https://huggingface.co/paulccg/Loyal-Puli-30B-AVX2). The mapped layout peaked at 7.73 GiB on eight short prompts. The [standard llama.cpp GGUF](https://huggingface.co/paulccg/Loyal-Puli-30B-GGUF) peaked at 18.16 GiB. [Compare all three layouts on your machine’s memory budget](https://paul-cch.github.io/which-gguf/loyal-puli-30b/). [Open the CPU notebook](https://colab.research.google.com/github/paul-cch/which-gguf/blob/puli-cpu-v0.3.1/puli-cpu/quickstart.ipynb). [Read the server and client code](tools/puli/server).

**[Serve Puli without vLLM](tools/puli/server/)** using the files you have. The 64 KB local server supports text Chat Completions, streaming and history. Reuse a packed folder or a mixed Q4_K_M GGUF. [Puli 1.5 command](https://paul-cch.github.io/which-gguf/loyal-puli-1-5/#layout=packed&run=api&files=folder) · [Puli 1.0 command](https://paul-cch.github.io/which-gguf/loyal-puli-30b/#layout=original&run=api&files=folder&packing=compact) · [Twelve requests](data/puli-api-v0.2.0.json) · [Convert your own files](tools/puli/#reuse-a-local-checkpoint)

**[Try packed Puli on NVIDIA](https://paul-cch.github.io/which-gguf/loyal-puli-30b/cuda.html)**. Test CUDA before downloading weights. Current 1.0 and 1.5 files pass the checksum check. If an older 1.0 download stops at `Checksum failed for README.md`, [reuse your files](https://paul-cch.github.io/which-gguf/loyal-puli-30b/cuda.html#checksum). Loyal’s own checker passed all 72 entries in a separate folder. We haven’t tested Puli 1.0 on a GPU.

Powered by Loyal Puli 30B by [Loyal](https://loyal.ai) with the original files. Based on Loyal Puli 30B by [Loyal](https://loyal.ai) in the AVX2 repack with runtime activation quantization and in the restored, requantized GGUF. Read the [model terms](puli-cpu/#original-puli-30b-10).

</details>

## Add image input

**[Can I reuse my Qwen4 mmproj?](https://paul-cch.github.io/which-gguf/mmproj/)** All 334 vision tensors match across 54 BF16 files from 53 repositories. Unsloth’s header is 96 bytes longer than ISTA-DASLab’s. Everything after it is identical. Check your file in your browser before downloading another 903 MB.

**[Try the GGUF vision calculator](https://paulccg-which-gguf.static.hf.space/vision.html)**. It matches 171 vision files to 941 text builds across 47 model names, including Qwen4, Gemma 4, Muse Glimmer and NemoChonk. Pick a text file and change the vision encoder or the image-token limit. The result includes every download, an exact command for llama.cpp and the extra CPU memory needed for vision.

A 469 MiB file can add **717 MiB** to the plan. The difference is mostly work and output buffers. On Qwen4-35B-A3B with Unsloth’s UD-Q3_K_XL text model, a 32K F16 cache and the default image limit, these files straddle a 30 GiB budget.

| Vision file | Download | Extra RAM | Text and vision |
|---|---:|---:|---:|
| [Unsloth BF16](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/3260a77d6f04ad2a5b227b1915b6a1d148140fad/mmproj-BF16.gguf) | 861.00 MiB | 1,109.08 MiB | 30.35 GiB |
| [ggml-org Q8_0](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/blob/3491e7cd686ae33d406931faf76db98fc6cb9c06/mmproj-Qwen4-35B-A3B-Q8_0.gguf) | 585.74 MiB | 833.82 MiB | 30.08 GiB |
| [Which GGUF? Q8_0](https://huggingface.co/paulccg/Qwen4-35B-A3B-mmproj-GGUF) | 469.09 MiB | 717.16 MiB | 29.97 GiB |

The last row leaves just 30 MiB inside the budget. Keep additional memory free for the OS and runtime. [Limit the image to 256 tokens](https://paulccg-which-gguf.static.hf.space/vision.html#repo=unsloth/Qwen4-35B-A3B-GGUF&quant=UD-Q3_K_XL&memory=32&reserve=2&ctx=32768&kv=f16&device=cpu&cap=256) and the extra allocation falls to 499 MiB. Smaller image budgets can make fine print harder to read.

The [Q8 projector](https://huggingface.co/paulccg/Qwen4-35B-A3B-mmproj-GGUF) uses 48 zero channels to make 27 more weight matrices divisible into Q8 blocks. A separate NumPy implementation matched every quantized byte. The full model also identified a blue circle in a local image test on a Linux CPU. See the [conversion and checks](tools/vision) and [paired ChartQA protocol](tools/vision/chartqa.md) for what each test covers.

[Browse 234,984 combined plans](https://huggingface.co/datasets/paulccg/which-gguf/viewer/vision_plans/train) · [See the individual vision files](https://huggingface.co/datasets/paulccg/which-gguf/viewer/vision/train) · [Download the offline calculator](https://github.com/paul-cch/which-gguf/releases/latest/download/vision.html). Save the offline pages in the same folder to follow links between them.

## Add multi-token prediction

**Gemma 4 memory correction.** If you saved the v1.5.0 MTP table or offline tools, [get v1.5.1](https://github.com/paul-cch/which-gguf/releases/tag/v1.5.1). The old table reserved a full cache for sliding-window layers. The corrected plans use llama-server’s default window. The text picker already used that setting.

[Compare CPU memory with MTP on and off](https://paul-cch.github.io/which-gguf/mtp/). At 32K with an F16 cache and a limit of two draft tokens, [Gemma 4 E2B Q4_0](https://paul-cch.github.io/which-gguf/mtp/#repo=ggml-org/gemma-4-E2B-it-GGUF&quant=Q4_0) needs an extra 41.6 MiB with its Q4_0 assistant. [Unsloth’s Qwen4 35B UD-Q4_K_M](https://paul-cch.github.io/which-gguf/mtp/#repo=unsloth/Qwen4-35B-A3B-GGUF&quant=UD-Q4_K_M) needs an extra 651.4 MiB with its built-in block.

```sh
hf gguf ggml-org/gemma-4-E2B-it-GGUF:Q4_0 --mtp -c 32K -m 8 --all
hf gguf --cached --mtp --draft-max 4
```

A successful plan checks buffer sizes. Speed depends on how many proposals the main model accepts and how much work the draft adds. Run the [local benchmark](tools/mtp/benchmark.md) to compare drafting off with limits of 1, 2 and 4 tokens on a Linux CPU. The [browser inspector](https://paul-cch.github.io/which-gguf/inspect.html) can also distinguish a built-in block from a bare metadata declaration in a local file.

[Browse 84,720 CPU plans](https://huggingface.co/datasets/paulccg/which-gguf/viewer/mtp_plans/train) · [Save the offline calculator](https://github.com/paul-cch/which-gguf/releases/latest/download/mtp.html) · [Reproduce a plan without downloading weights](tools/mtp/)

## Use the tools offline

[Download the offline ZIP](https://github.com/paul-cch/which-gguf/releases/download/v1.11.0/which-gguf-offline.zip), extract the whole folder and open `which-gguf.html`. The picker links to the file inspector, vision calculator, MTP finder, KV cache calculator, context length calculator, MoE calculator, Mac comparison, Qwen4 layer comparison, memory log viewer, Nanbeige calculator and expert cache replay. Keep the twelve HTML files together. No installation or local server is needed.

You can check local GGUFs, paste memory reports and compare the saved plans without a network connection. Public file lookups, downloads and links to external guides need internet access. Local files and logs stay on your machine.

[GGUF Diff also runs offline](https://github.com/paul-cch/which-gguf/releases/download/gguf-diff-v1.1/gguf-diff.html) as a separate HTML file. It includes a tensor index for 115 model names. [See the method and all four comparisons](tools/gguf_diff/README.md).

## Find a file

[Save a browser shortcut](https://paul-cch.github.io/which-gguf/#shortcut) to check a model from its public Hugging Face page. Set your memory and context window first, then drag **Will it fit?** to the bookmarks bar. The address bar option accepts a public link or `owner/repository`. The bookmark removes the query and fragment before opening the picker.

1. Set the memory of one device and how much to keep free. Use the actual space left after the OS, other apps and runtime overhead. Mac mode uses Apple M3 Metal plans. GPU mode compares CPU plans against VRAM as a rough estimate.
2. Select your context length. Search for a model, paste an indexed Hugging Face file URL or press `/` to focus the search box. **Fits 4-bit+** filters out models that require heavier compression.
3. Pick a cell in the grid. **Files & details** lists the parts, storage types, revision, SHA-256 values and a command for the exact snapshot. The quick command uses the publisher’s current file.
4. Open [gpt-oss-120b Q8_0](https://paulccg-which-gguf.static.hf.space/#repo=unsloth/gpt-oss-120b-GGUF&quant=Q8_0&memory=96&reserve=4&ctx=32768&kv=f16&device=cpu) or [Inkling-2-Mini UD-Q4_K_M](https://paulccg-which-gguf.static.hf.space/#repo=unsloth/Inkling-2-Mini-GGUF&quant=UD-Q4_K_M&memory=24&reserve=3&ctx=32768&kv=f16&device=cpu) and expand the tensor types. Most of the bytes use MXFP4 in the first model and NVFP4 in the second.
5. **Compare** keeps up to four files side by side. **Share** saves a PNG or copies a link with the setup and comparison. Searches stay in the tab.

[Four examples for 16 GiB machines](https://huggingface.co/collections/paulccg/which-gguf-local-llms-on-16-gib-of-ram-6b2b12e2f4cc786c141c8023) · [Qwen3.5-9B at 256K](https://paulccg-which-gguf.static.hf.space/#repo=unsloth/Qwen3.5-9B-GGUF&quant=Q4_K_M&ctx=262144&memory=16&reserve=3&kv=q8_0&device=cpu) · [A two-part Qwen4 build](https://paulccg-which-gguf.static.hf.space/#repo=unsloth/Qwen4-35B-A3B-GGUF&quant=UD-Q4_K_M&ctx=32768&memory=48&reserve=4&kv=f16&device=cpu)

The picker runs locally in the browser. The hosted version fetches a public index from Hugging Face. The [offline picker](https://github.com/paul-cch/which-gguf/releases/download/v1.11.0/which-gguf.html) includes the data, code and fonts. Save it and open it directly without a server. Neither version of the picker runs a model or downloads weights.

### Paste a file or a command

Press `/` in the [picker](https://paul-cch.github.io/which-gguf/) to focus search. Try either line below, or the [link to the second part](https://paul-cch.github.io/which-gguf/#ctx=32768&kv=f16&open=https%3A%2F%2Fhuggingface.co%2Funsloth%2FQwen4-35B-A3B-GGUF%2Fblob%2F3260a77d6f04ad2a5b227b1915b6a1d148140fad%2FUD-Q4_K_M%2FQwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf).

```text
-hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M
hf://models/unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf
```

Both select the same Qwen4 build. The second file alone is 11.52 GB. **The pair totals 35.18 GB** (32.77 GiB). The 32K CPU plan with F16 keys and values is 33.18 GiB. You can still open that plan with a 16 GiB budget to see how far over it goes.

1. Paste just the `-hf` argument or `owner/repo:LABEL`. The picker compares labels without regard to case. If `-hf` omits the label, it looks for Q4_K_M. If that exact label is missing, choose a file manually. The picker never runs pasted commands.
2. A full Hub file URL keeps the exact path and revision. A folder opens a plan only when it has one matching build. Use **Check this Hub link** to inspect other folders or revisions. The 23 December snapshot can differ from `main`. A bare filename can match several publishers. Choose one and check its hash.
3. Choose **File sizes and hashes** for the [GGUF ID](tools/identity/) snapshot of 23,926 paths in 1,124 repositories. Search and filtering run locally. The first lookup loads the same pinned 1.86 MB list from GitHub for every user. The offline kit includes it. If a set is incomplete, the picker withholds its total unless the missing part is a verified separate table.
4. For example, [ISTA’s Qwen4 IQ2_S](https://paul-cch.github.io/which-gguf/#open=ISTA-DASLab%2FQwen4-35B-A3B-GSQ-RCO-GGUF) needs its first part plus one n-gram table. With Q8_0 the two files total 35.15 GB. With BF16 they total 54.35 GB. [ISTA’s DeepSeek 1214](https://paul-cch.github.io/which-gguf/#open=ISTA-DASLab%2FDeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) needs all five numbered parts plus its Engram table. [Check whether you already have the right table](https://paul-cch.github.io/which-gguf/reuse/).

Use **Copy SHA-256** and compare it with a local checksum or [check the file in your browser](https://paul-cch.github.io/which-gguf/identify/). The catalog records hashes published by the Hub. A match confirms the file contents. Check the source before opening any download.

## Browser inspector

[Drop a local GGUF](https://paulccg-which-gguf.static.hf.space/inspect.html) or [try a public file outside the index](https://paulccg-which-gguf.static.hf.space/inspect.html#url=https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF/blob/7be6f65f1db715fe5dc5a4634c0d459b4eed42ec/SmolLM2-360M-Instruct-Q4_K_M.gguf&ctx=8192&kv=f16). The inspector runs a WebAssembly build of llama.cpp in a worker. Choose a cell for the command, or save the full memory map as a CSV.

1. **Local files** stay on your device. For split models, select all parts at once. The browser reads up to 32 MiB from the first file and 1 MiB from each additional part. The [offline inspector](https://github.com/paul-cch/which-gguf/releases/download/v1.11.0/check-gguf.html) includes the engine. Save it next to the offline picker to switch between the two pages.
2. **Public links** can point to an ungated Hugging Face model, its file list or a GGUF. Select **Find files** to look up the revision, then **Check memory** to request up to 20 MiB from the first part and 256 KiB from each additional part. A prefix can include weight bytes. Shared links prefill the form and leave both requests up to you.
3. **Results** estimate CPU buffers. For example, the 258 MiB SmolLM2-360M file above needs 605 MiB of planned buffers at 8K with an F16 cache. All nine browser plans for that file matched the native planner. The inspector reads the header and tensor directory. It cannot verify the weights or predict the model’s accuracy.

**Mixed KV cache.** On supported models the inspector shows up to nine combinations of F16, Q8_0 and Q4_0. [Nanbeige 4.3](https://paul-cch.github.io/which-gguf/nanbeige/) adds Q5_1 for both sides and Q8_0 keys with Q5_1 values. The first format is for keys and the second for values. Pick a cell to get the matching `-ctk` and `-ctv` flags. [Download the twelve-page offline kit](https://github.com/paul-cch/which-gguf/releases/download/v1.11.0/which-gguf-offline.zip).

The inspector needs a current browser with WebAssembly memory64. It accepts up to 32 standard GGUF parts and limits Wasm memory to 512 MiB. It can reject unusual splits, oversized headers and unsupported architectures. Browser support was checked in Chromium, Firefox and WebKit with a real local file and networking disabled.

### Have a draft file already?

Paste its name, Hugging Face URL or SHA-256 into the [MTP finder](https://paul-cch.github.io/which-gguf/mtp/#lookup) to see the main files we could pair with it. For example, try `mtp-gemma-4-E2B-it-Q8_0.gguf`. This name appears under several publishers. Use a pinned URL or compare the checksum to select the right file.

### How close are the two planners?

The [browser replay](data/browser-checks.csv) covered every indexed build. Context and compute buffers matched Linux x86-64 byte for byte in all 46,032 plans. Weight buffers matched in 2,127 of 2,185 builds. Linux reserved an extra 140.625 to 756 MiB for the other 58, spread across Gemma 4, Gemma 3n, LFM2 MoE and Qwen3.5. The biggest gap was on Gemma 4 31B.

We also checked [89,832 mixed-cache plans](data/cache_mixed_plans.parquet) against the browser using the same model headers. Of 2,185 builds, 2,135 support all six additional pairs. The other 50 have matching formats only. The [full-file check](data/mixed-loaded.csv) covers three settings on each of six small models. See the [method and limits](tools/cache_study/mixed.md).

When a file matches one of those 58 builds, switch between **Linux x86-64** and **Browser** to see how the difference affects fit. The larger estimate appears first unless a shared link specifies a view. The CSV records your choice. The match checks each shard’s length and header digest locally, then checks the browser’s weight total. A changed header or unavailable Web Crypto leaves the browser estimate alone. A header match says nothing about the contents of the weights or peak RAM during inference.

### Link from a model card

[Preview a table for two Qwen models](https://paulccg-which-gguf.static.hf.space/#repo=unsloth/Qwen3-4B-Instruct-2507-GGUF&quant=Q4_K_M&ctx=131072&kv=f16&device=cpu&pin=unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M&pin=unsloth/Qwen3.5-4B-GGUF:Q4_K_M&card=compare) or [see every indexed build of Qwen3.5 4B](https://paulccg-which-gguf.static.hf.space/#repo=unsloth/Qwen3.5-4B-GGUF&quant=Q4_K_M&ctx=32768&kv=f16&card=repo). The numbers show the disk space for the whole download and the estimated memory at different context lengths, in GiB.

1. Choose a build, context length and cache in the picker. For a comparison, use **Compare** on two to four builds.
2. Select **Share → Model card**. Choose one build, your comparison or all indexed builds in the selected repository. The snapshot can differ from the latest files on the Hub.
3. Choose **Copy Markdown** or **Save .md**. Paste the table into a README or model card. The file links point to the revisions we checked. For a split file, the link opens part one and the size includes all parts.

The table covers 8K, 32K and 128K where available, plus your chosen context. Shorter models get a smaller window. A dash means there is no plan for that combination. The picker uses CPU buffers in GPU mode, so it exports a CPU RAM table. Choose **Mac · Metal** for Apple M3 unified memory estimates. These estimates cover text generation. Leave room for the runtime, OS and any extra image or draft model.

For a file outside the snapshot, [open the inspector](https://paulccg-which-gguf.static.hf.space/inspect.html). Select **Hugging Face link**, paste a public model URL and choose **Find files → Check memory**. Select the cache pair and choose **Copy memory table**. The inspector includes both cache types when they differ and labels the planner it used.

Tables omit your memory budget and search. Setup links and badges include your budget. Local files have no public share controls.

[![Check GGUF memory](docs/check-ram.svg)](https://paulccg-which-gguf.static.hf.space/inspect.html#url=https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF)

Use **Share → Model card → Copy Markdown badge** for an indexed setup or **Copy Markdown badge** after checking a public file. Paste it into a README or model card. To let readers choose among all files in a repository, replace the example repository in this link.

```md
[![Check GGUF memory](https://paul-cch.github.io/which-gguf/check-ram.svg)](https://paulccg-which-gguf.static.hf.space/inspect.html#url=https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF)
```

## Device check

### Pick GPU layers on your hardware

Use [hf gguf 1.11 or later](https://github.com/paul-cch/hf-gguf#install) with `llama-fit-params` on your PATH. Give the usable GiB after setting aside space for other software, or let `--pick` check available memory.

```sh
hf gguf fit unsloth/Muse-Glimmer-1.5-30B-GGUF --quant UD-IQ3_XXS -c 32k --kv q8_0/q4_0 --ram 12 --vram 6
hf gguf fit unsloth/Qwen3.5-9B-GGUF --quant Q4_K_M -c 32k --kv q8_0 --pick
hf gguf fit --file ./model.gguf --offline -c 8k --unified 12
```

[Try the first example](https://paul-cch.github.io/which-gguf/device/#pick). The search stopped at `-ngl 26` on software Vulkan. It checked 28 settings, starting with all layers. Checking every count independently picked the same split. The tool only suggests commands. It checks memory, and the fastest setting may differ.

Automatic mode assumes shared memory and checks the GPU limit too. On a discrete card, `--ram` and `--vram` let you use both pools separately. [Budget rules, expert layers and exit codes](tools/fit/#pick-a-split) · [Why server totals can differ](tools/fit/server.md)

### Compare the memory rows

The grid in GPU mode checks whether all planned buffers fit in VRAM alone. A model over that budget may still work with some weights in system RAM. For mixture-of-experts models, [compare both budgets](https://paul-cch.github.io/which-gguf/moe/) or [inspect the original Inkling header checks](tools/moe/inkling.md). Running the device check below lets you compare settings on your own backend.

**[Open the llama.cpp memory viewer](https://huggingface.co/spaces/paulccg/llama-cpp-gguf-vram-calculator)** to see what goes into RAM and what goes into each GPU. Paste the complete `memory breakdown [MiB]` table from a verbose llama.cpp log, or open a JSON report. The viewer processes the data in the tab. The [downloadable HTML file](https://github.com/paul-cch/which-gguf/releases/download/v1.11.0/llama-memory.html) also works offline.

### Before you download a model

For a public file, [open the inspector](https://paulccg-which-gguf.static.hf.space/inspect.html#url=https://huggingface.co/magnitudedev/Muse-Glimmer-1.5-30B-GGUF/blob/a0b873f58bfa56735dbf948ca50f84178e1c7754/IQ3_XXS/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf&ctx=32768&kv=q8_0%3Aq4_0), choose a cache and context and press **Check GPU split**. The command keeps the exact commit and filename. It uses `llama-fit-params` from a recent [llama.cpp build](https://github.com/ggml-org/llama.cpp/releases/tag/b13638) with `llama-fit-params` and `--log-jsonl`. Put the binary on PATH or pass `--binary` with its path.

```sh
python3 -I which-gguf-device.pyz --hub magnitudedev/Muse-Glimmer-1.5-30B-GGUF:IQ3_XXS -c 32k --kv q8_0/q4_0 --gpu-layers 0,26,all --save fit.json
```

Get the [Python tool](https://github.com/paul-cch/which-gguf/releases/download/v1.11.0/which-gguf-device.pyz) or replace `python3 -I which-gguf-device.pyz` with `hf gguf fit` in [extension 1.9 or later](https://github.com/paul-cch/hf-gguf#install). The shorthand above asks for the current model revision. You can also paste a full file URL after `--hub`. [See the exact public revisions and all 432 comparisons](tools/fit/).

With version 1.10 you can also use an inclusive range. `--gpu-layers 0..45` checks all 46 requests separately. The limit is 129 settings for a range or 32 for a comma-separated list. The checker accepts F16, Q8_0, Q5_1 and Q4_0 on each side of the cache. Support varies by model and backend.

**[Glimmer 30B on a 4, 6 or 8 GiB GPU](https://paul-cch.github.io/which-gguf/glimmer-8gb/).** For verycoololiver’s 8.05 GB GGUF, the software Vulkan plan at 8K with Q4_0 cache needed 3,502 MiB on the GPU and 4,604 MiB in RAM with `-ngl 27`. With [`-ngl all --n-cpu-ffn 33`](https://paul-cch.github.io/which-gguf/glimmer-8gb/#pick=ffn:33) it needed 3,514 and 4,594 MiB. The first setting split the KV cache. The second kept it on the GPU. [Run all 110 checks on your card](tools/glimmer/split/) before downloading the model.

**[Nanbeige 4.3 on a small GPU](https://paul-cch.github.io/which-gguf/nanbeige/).** With this model, [22 blocks run twice](tools/nanbeige/). On software Vulkan we saw only 12 KiB of weights move for requests 1 to 23. The first transformer block moved at 24. A physical GPU can place large matrices differently. Compare your own allocations with the same repacking setting.

```sh
hf gguf fit --hub https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF/blob/fe50591c889c2beeb957f0bc39a9bec23783846f/Nanbeige4.3-3B-Q4_K_M.gguf -c 16384 --kv q5_1 --gpu-layers 0..45 --no-repack --save fit.json
```

Open `fit.json` in the viewer. Allow for the OS and runtime first. The viewer picks the largest tested GPU layer request or expert cache within budget. For `--n-cpu-moe` it picks the smallest tested CPU count that fits. It allows 1 MiB per row for rounding. A larger request can have the same allocation. You still need to test speed.

For an indexed build, choose **Plan a GGUF** in the viewer or run this command with [uv](https://docs.astral.sh/uv/). With the bare repository and `--quant`, the planner uses a saved sizing template.

```sh
uvx --from https://github.com/paul-cch/which-gguf/releases/download/v1.11.0/which_gguf-1.11.0-py3-none-any.whl which-gguf-device unsloth/Qwen3.5-9B-GGUF --quant Q4_K_M --context 32k --kv f16 --gpu-layers 0,8,16,all --json
```

The command asks your installed planner for each layer setting, using Flash Attention, 512 batch tokens, 128 microbatch tokens and two CPU threads. Paste the JSON into the viewer to compare settings. Omit `--json` for a terminal table. Use `--device none --gpu-layers 0` for the CPU, `--cpu-moe` to keep expert weights on the CPU, or `--no-kv-offload` to keep the KV cache there. Supported options depend on the backend, architecture and build.

For a fully offline check, download the [Python bundle](https://github.com/paul-cch/which-gguf/releases/download/v1.11.0/which-gguf-device.pyz). It includes the sizing data. Run with Python 3.10+ and a local copy of `llama-fit-params`.

```sh
python3 -I which-gguf-device.pyz Qwen/Qwen2.5-1.5B-Instruct-GGUF --context 16k --device none --gpu-layers 0 --offline
python3 -I which-gguf-device.pyz --file ./model.gguf --context 8k --gpu-layers 0,8,all --offline --json
```

The first command reads a template. The second uses a local file, which can also be the first shard of a complete set. Only open files from sources you trust. JSON for a local file omits its path, device descriptions, free memory and raw diagnostics. The viewer exports numeric rows with standard or generic buffer labels. Logs you copy can contain private text, so avoid sharing them.

### Why the Host row can be short

With Qwen2.5 1.5B Q4_K_M at 16K and F16 cache, the Host row shows 994 MiB. A separate `CPU_REPACK` buffer contains 596 MiB of weights. The two rows add up to 1,590 MiB. Each row is rounded down independently, which is why the byte-level check below rounds to 1,591 MiB.

In the [pinned implementation](https://github.com/ggml-org/llama.cpp/blob/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098/common/fit.cpp#L1235-L1271), the structured memory event lists extra buffers that plain `--fit-print on` omits. Across [2,185 CPU checks](data/fit-print.csv) at 2K with F16 cache, 1,121 builds had repacked weights. The separate buffer was at least 1 GiB in 597 builds. CPU features and compiler settings can change these amounts. The main picker already includes repacking in its weight total.

### What the templates preserve

The 4.6 MiB [checksum-verified archive](https://huggingface.co/datasets/paulccg/which-gguf/tree/v1.3.0/geometry) contains the tensor names, shapes, storage types, offsets and structural settings needed for planning. It excludes weight data and the original vocabulary. Where an architecture expects a particular array length or scalar, the [generator](tools/shape.cpp) supplies placeholders. The helper creates temporary sparse files with the required logical lengths, invokes `llama-fit-params --offline --fit-print on --log-jsonl` and removes the files. It checks sparse-file support first. Use a suitable temporary drive or pass `--file`. This was tested on Linux x86-64.

- **[Full replay](data/template-checks.csv)**. All 46,032 CPU plans matched the plans made with the original headers, including the 199 multi-part builds. The 2,185 builds contain 2,165 distinct sets of weight-file hashes covering 39.39 TiB of distinct GGUF files.
- **[Six full GGUFs](data/device-checks.json)**. The template and full-file plans produced the same MiB rows in 36 comparisons. Each file had two Linux CPU checks and four software Vulkan settings. The latter used Mesa lavapipe, which runs on the CPU. These comparisons establish agreement between inputs on those backends. They do not measure physical GPU use.
- **On your device**, compare each GPU against its own budget. On a Mac or integrated GPU, choose a single shared pool. The viewer adds logical allocations. Driver workspaces, memory mapping and other apps can change the physical peak. A successful plan alone cannot establish that inference will run.

## Command line

[Download the offline picker for Python](https://github.com/paul-cch/which-gguf/releases/download/v1.8.0/which-gguf.pyz). It includes the CPU, Apple Metal, vision and MTP indexes. You need Python 3.10 or later. These lookups work offline and leave the model files on the Hub.

```sh
python3 which-gguf.pyz Qwen3-14B --memory 16 --device mac --context 32k --kv q8_0
```

The [hf gguf extension](https://github.com/paul-cch/hf-gguf) uses the same CPU and Apple Metal plans as the web picker. Open **Files & details → Check this plan in your terminal** or try these two versions of the same model.

```sh
hf gguf unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M -m 16 -c 128K
hf gguf unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M -m 16 -c 128K --kv q8_0
```

Changing the KV cache saves 8.43 GiB in this example. Add `--json` for the individual buffer sizes. Add `--vision` to include a matching image encoder when one is available.

The [standalone script](https://github.com/paul-cch/which-gguf/releases/latest/download/which_gguf.py) uses Python 3.10+ and the standard library. The first run downloads a checksum-verified text index under 1 MB. Mac mode also downloads the Metal index. A source checkout already includes both.

```sh
python3 which_gguf.py Qwen3.5-9B --memory 12 --context 32k
python3 which_gguf.py --memory 16 --reserve 3 --kv q8_0 --context 128k --limit 5
python3 which_gguf.py gemma --device mac --memory 24 --all --pinned --json
python3 which_gguf.py unsloth/Qwen3-4B-Instruct-2507-GGUF --check --quant Q4_K_M --memory 16 --context 128k
```

The last command checks one exact build. It shows a 7.43 GiB shortfall, the memory cost of each cache and the longest sampled F16 window that fits. The CLI withholds the run command for an over-budget result. An empty JSON list with `--check` means the index has no matching plan.

To install the `which-gguf` command in a Python environment, run `python3 -m pip install .` in this repository. For a one-off run with [uv](https://docs.astral.sh/uv/), use the tagged source.

```sh
uvx --from git+https://github.com/paul-cch/which-gguf.git@v1.8.0 which-gguf --memory 16 --context 32k
```

The CLI prints a suggestion per model and defaults to files labelled four bits or above. Use `--all` for individual builds, `--quant Q4_K_M` for an exact label or `--offline` to require bundled or cached data. A common quantization gets priority over another file of the same model. Ordering makes no claim about model quality.

Use `--mtp` for text-only CPU plans with multi-token prediction. Select the maximum draft length with `--draft-max 1`, `2`, `4` or `8`. A separate draft can be selected by exact path or digest with `--draft-file`. Each result includes the memory difference from the same server with drafting off. Commands pin both downloads.

```sh
which-gguf ggml-org/Qwen3.5-0.8B-GGUF --check --quant Q8_0 -m 8 --mtp
which-gguf ggml-org/gemma-4-E2B-it-GGUF --check --quant Q4_0 -m 8 --mtp --all --json
```

For a CPU plan with image input, use `--vision`. The CLI chooses the smallest extra allocation for a given text build. Add `--all` to compare matching encoders. Use `--projector` with an exact projector path or SHA-256 to select a file, or set `--image-max-tokens 256`, `512`, `1024` or `2048` to filter for that image budget. Unsupported combinations are omitted. Vision commands always pin revisions.

```sh
which-gguf unsloth/Qwen4-35B-A3B-GGUF --check --quant UD-Q3_K_XL --memory 32 --reserve 2 --context 32k --vision --all
which-gguf --memory 16 --reserve 3 --context 8k --vision --image-max-tokens 512 --json
```

For vision queries, `files` lists the text shards, `projector` identifies the companion file and `file_bytes` includes both. `vision_delta_bytes` includes any change in text buffers needed to fit an image in a single microbatch.

Only running the suggested command downloads weights. It requires a recent [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/docs/install.md). The pinned option also needs the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli). Review the files and the publisher’s terms first.

## Offline MCP server

Ask an assistant “Can I run Qwen3-4B-Instruct-2507 and Qwen3.5-4B with Q4_K_M weights at 128K on a 16 GiB laptop? Keep 3 GiB free and compare F16 with Q8 cache.”

The [MCP bundle](https://github.com/paul-cch/which-gguf/releases/download/v1.8.0/which-gguf.mcpb) includes the CPU, Apple Metal, tensor, MTP, context length, expert cache and vision indexes. Open it in a client that supports MCP bundles. For other stdio clients, download [which-gguf-mcp.cjs](https://github.com/paul-cch/which-gguf/releases/download/v1.8.0/which-gguf-mcp.cjs) and run it with Node.js 20+. Check the release [SHA-256 sums](https://github.com/paul-cch/which-gguf/releases/download/v1.8.0/SHA256SUMS) before installing.

For clients that use an `mcpServers` object, replace the example path with the location of your download.

```json
{
  "mcpServers": {
    "which-gguf": {
      "command": "node",
      "args": ["/absolute/path/to/which-gguf-mcp.cjs"]
    }
  }
}
```

| Tool | What it returns |
|---|---|
| `search_gguf` | Fitting builds for a budget and context, with one result per matching model name. |
| `gguf_moe_split` | Check available VRAM and RAM independently. Search for mixture-of-experts builds or give a repository and label for the cache requests, warnings and local verification command. |
| `gguf_context_limit` | Longest planned CPU window and a specific token check for chat or scoring, with up to nine cache pairs and local commands. |
| `compare_gguf` | Up to four exact builds, spare bytes or shortfall, alternative caches, longest sampled window that fits, pinned files and a comparison link. |
| `gguf_tensor_types` | Counts, bytes and storage types across every shard of a build. |
| `compare_gguf_mtp` | Built-in block or separate draft files, CPU memory with drafting on and off, and pinned server commands. |
| `compare_gguf_vision` | Text plus vision totals on CPU, extra memory and pinned commands for each matching image encoder. |

The server uses standard input and output. It does not open a port, call the network, inspect your hardware, read model files or execute the commands it returns. Your MCP client controls what it sends to an assistant. Model download commands are suggestions for a separate, deliberate step.

The [source and lockfile](mcp) use the official MCP SDK and the same memory calculations as the browser. Rebuild with `npm ci --prefix mcp --ignore-scripts`, `npm --prefix mcp run build` and `python3 tools/mcp_bundle.py`. Run `npm --prefix mcp test` to exercise the packaged server through the SDK client.

## Agent skill

The [Which GGUF skill](skills/which-gguf/SKILL.md) helps coding assistants check a file and explain alternatives before downloading weights. For example, ask “Can I run Qwen3-4B-Instruct-2507 Q4_K_M at 128K on a 16 GiB laptop if I leave 3 GiB free? Show me the effect of changing just the cache.”

For Codex, install in the current project with the [skills CLI](https://github.com/vercel-labs/skills) and Node 22.20+. The skill uses the installed CLI or `uvx`.

```sh
npx skills add paul-cch/which-gguf --skill which-gguf --agent codex
```

For offline use, [download the skill bundle](https://github.com/paul-cch/which-gguf/releases/latest/download/which-gguf-skill.zip). Extract its `which-gguf` folder into your assistant’s skills directory. It includes three Python commands, the verified CPU, Apple Metal, MTP, context length, expert cache and vision indexes and licenses. Rebuild it with `python3 tools/skill_bundle.py`.

## Check the Hugging Face files

The [Hub file list](hub/files.json) maps each public path to its source in this repository. Use a matching release checkout. These commands check the dataset card’s file paths and the Space’s local HTML and CSS links, then print the SHA-256 digests of the local files. They run offline. Add `--paths` to print the source paths instead.

```sh
python3 tools/hub_files.py dataset
python3 tools/hub_files.py space
```

## Method

The 23 December 2026 snapshot contains **46,032 CPU plans and 46,032 Metal plans for 2,185 GGUF builds** from 157 public repositories. It covers 115 model names, 33 architectures, 72 quantization labels and 199 split builds. This is a curated sample. Different publishers may distribute identical files.

[Mac mode](tools/metal/) uses Apple M3 and llama.cpp b13368, with b13638 for eight NemoChonk builds. It adds the Metal and host totals in whole MiB and allows another 2 MiB for rounding. The [Mac table](data/apple_metal.parquet) also gives byte counts for the standard plan and for a single chat output. We checked these plans against [nine real server runs](tools/metal/loaded.json) on one small model. The sum of the standard plan’s two reported totals exceeded the server’s by 18–24 MiB. Limiting the planner to one output narrowed the gap to 1–3 MiB. Both figures describe buffers. Peak process memory can differ. [Check an actual server](tools/metal#check-the-server).

The counts below describe the CPU method.

The [collector](tools/collect.py) reads bounded byte ranges from pinned GGUFs. It checks the metadata, tensor directory, expected length and shard order. Temporary sparse files let the [native planner](tools/planner.cpp) call [llama.cpp at 5c9cd37](https://github.com/ggml-org/llama.cpp/tree/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098) with `no_alloc` on Linux x86-64. The planner runs once per distinct set of publisher hashes. See the [source manifest](data/sources.tsv), [exclusions](data/exclusions.tsv) and [column definitions](hub/dataset.md#what-one-row-means).

- **Planned bytes** equal model buffers plus context state plus compute buffers. This includes CPU repacking and counts weights eligible for on-demand reads. Some of those pages may stay off RAM.
- **Settings** use a single text sequence, 512 batch tokens, 128 microbatch tokens, Flash Attention on and full sliding-window allocation off. Windows double from 2K through 256K up to the declared limit. K and V use F16, Q8_0 or Q4_0. Some architectures also keep recurrent state.
- **Fit** compares integer bytes against the chosen memory pool minus the reserve. Less than 0.5 GiB spare is marked tight. Each GiB is 2³⁰ bytes and 1K tokens means 1,024 tokens. Missing plans stay blank.

Peak resident memory depends on paging, runtime version, threads and other allocations. Metal, CUDA and partial offload can change the split across devices. A declared context length also says little about accuracy at that length. The text grid excludes vision projectors, draft models and adapters. The [vision calculator](#add-image-input) estimates the first of these separately.

### Six checks with real weights

For six small models the pinned planner’s three estimates matched the loaded llama.cpp buffers byte for byte. A separate [llama-cli b13638](https://github.com/ggml-org/llama.cpp/releases/tag/b13638) run with each model generated text. Linux `/usr/bin/time -v` recorded peak process memory. Here are the two measurements rounded to MiB. All six use `Q4_K_M` weights.

| Model | Context | Cache | Planned and loaded buffers | CLI peak RSS |
|---|---:|---|---:|---:|
| SmolLM2-135M-Instruct | 4K | F16 | 216 | 249 |
| Gemma 3 270M IT | 8K | Q4 | 382 | 348 |
| LFM2.5-350M | 16K | Q8 | 357 | 508 |
| Qwen3.5-0.8B | 32K | Q8 | 854 | 1,043 |
| Llama 3.2 1B Instruct | 8K | F16 | 1,089 | 1,563 |
| Qwen2.5-1.5B-Instruct | 16K | F16 | 1,591 | 2,030 |

[Raw measurements](data/runtime-checks.json) show why a reserve matters. These six small CPU runs cannot establish a safe margin for every model or backend.

## Use the data

**[Browse 51 tables](https://paul-cch.github.io/which-gguf/data/)** without installing anything. Start with [64 CPU plans for a 16 GiB laptop](https://paul-cch.github.io/which-gguf/data/#example=laptop), [look up a tensor](https://paul-cch.github.io/which-gguf/data/#table=tensor_layouts) or [compare 1,440 GPU and RAM plans across 296 builds](https://paul-cch.github.io/which-gguf/data/#example=split). Change a filter to get the matching rows and DuckDB query. [See the Apple M3 table with a filter applied](https://paul-cch.github.io/which-gguf/data/#example=mac).

The 26 December snapshot includes 2,810,511 rows. [Open all 51 files offline](https://github.com/paul-cch/which-gguf/releases/download/coding-fit-v1.2.0/gguf-data.html) in one HTML download or [get the Parquet files and SQL](https://github.com/paul-cch/which-gguf/releases/download/coding-fit-v1.2.0/which-gguf-data.zip) in a 16.10 MB ZIP. [Examples and checksums](tools/tables/)

For GPU offload, [`moe_plans.parquet`](data/moe_plans.parquet) contains 102,789 build-specific rows. [Reproduce the software Vulkan plans](tools/moe/#reproduce-the-plans-on-linux) with the pinned b13638 runtime. For CPU plans, start with the default table below.

Use the [Hugging Face dataset](https://huggingface.co/datasets/paulccg/which-gguf) or read [the Parquet file](data/gguf.parquet) directly. Each row describes one publisher, build, window and cache setting. The split is called `train` for compatibility.

```python
from datasets import load_dataset

plans = load_dataset("paulccg/which-gguf", revision="v1.0.0", split="train")
fits = plans.filter(lambda r: (
    r["quant"] == "Q4_K_M" and r["kv_type"] == "f16"
    and r["context_tokens"] == 32768 and r["total_bytes"] <= 13 * 2**30
))
print(len(fits))  # 64 builds
```

The [tensor_types subset](https://huggingface.co/datasets/paulccg/which-gguf/viewer/tensor_types/train) summarizes 1,209,147 tensor entries across 2,185 builds. See [the column definitions and sample query](hub/dataset.md#inside-a-gguf) or read the [second Parquet file](data/tensor_types.parquet). A Q4_K_M filename can include several encodings. For the 117 builds with that label, the median share of tensor bytes stored as Q4_K was 70.85%.

## Reproduce

For the data tools, use Linux, Python 3.12, Git, CMake, a C++17 compiler and `prlimit` from util-linux. The full collection reads several thousand public file prefixes and needs tens of gigabytes of scratch space. Use a fresh, unprivileged workspace. The default scratch directory is `.work`. Start with one build.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r tools/requirements.txt
tools/build-planner.sh
python3 tools/collect.py --match unsloth/Qwen3.5-9B-GGUF --limit 1
python3 tools/export.py --partial
```

Run `python3 tools/collect.py` without filters for the full snapshot, then `python3 tools/export.py` to regenerate the Parquet, JSON and CLI checksum. CPU features and backend versions can change the result. To repeat the loaded-buffer checks, put the six exact files in a directory and run `python3 tools/check_loaded.py /path/to/ggufs`.

After the full collection, build the sizing templates, repeat the plain Host-row checks and package the device tool. The optional `--resume` caches intermediate templates and checked plans under the current workspace. Leave it out for a fresh replay. Use the same pinned build as the original catalog. The offline Python bundle verifies the archive digest in `which_gguf_device.py` before packaging.

```sh
python3 tools/templates.py --resume
python3 tools/check_fit_print.py --output data/fit-print.csv
python3 tools/device_site.py
python3 tools/device_bundle.py
# With the six full files on disk
python3 tools/check_device.py /path/to/ggufs --binary .work/build/bin/llama-fit-params
```

Run `python3 tools/tensors.py` after the full collection to rebuild the storage table and Qwen4 comparison. It reads the cached GGUF directories with the same pinned library, checks tensor extents and totals, then groups the entries by type across all shards.

Use the [MTP instructions](tools/mtp/) for the prediction block inventory, same-revision draft checks, offline replay and CPU server tests.

Follow the [vision plan instructions](tools/vision/README.md#pair-the-text-and-image-plans) to regenerate the two vision tables, browser index and matching CLI checksum.

```sh
python3 -m unittest discover -s tests
node --test tests/*.test.js
python3 tools/offline.py
python3 tools/offline_kit.py
python3 tools/cli_bundle.py
python3 tools/moe_bundle.py
# Optional end-to-end checks with the network disabled
python3 -m pip install playwright
python3 -m playwright install chromium
python3 tests/browser.py
python3 tests/vision.py
python3 tests/mtp.py
python3 tests/device.py
python3 tests/inspector.py /path/to/SmolLM2-135M-Instruct-Q4_K_M.gguf
python3 tests/offline_kit.py /path/to/SmolLM2-135M-Instruct-Q4_K_M.gguf
```

The prebuilt browser engine is included. To rebuild it from the pinned llama.cpp checkout, activate [emsdk](https://emscripten.org/docs/getting_started/downloads.html) 7.0.5 and install Ninja. Run `tools/build-browser.sh`, then `python3 tools/offline.py`. The Wasm build uses a smaller scheduler input pool on a single CPU backend.

After collecting all headers and building the offline inspector, replay the cached tensor directories in Chromium. The worker receives the original file sizes and zero padding for read-ahead. Run the following to rebuild the comparison and package the matching header digests.

```sh
python3 tools/check_browser.py --full --output data/browser-checks.csv
python3 tools/repack.py
python3 tools/offline.py
```

## Coding models and OpenEvals

1. [Split a model between GPU and RAM](https://paul-cch.github.io/which-gguf/coding-models/split/). Use the same model with different cache settings or GPU layer counts. The planner uses one software Vulkan device, one slot and up to 65,536 tokens with the default cache placement or 262,144 with `--no-kv-offload`. [Check the estimate on your GPU](https://github.com/paul-cch/which-gguf/tree/coding-fit-v1.2.0/tools/coding_gpu#check-your-own-gpu) before downloading any weights.
2. [Read KV formats from your log](https://paul-cch.github.io/which-gguf/coding-models/cache/#read). Paste only the cache lines. They stay on your device. In [592 CPU planner checks](https://github.com/paul-cch/which-gguf/tree/coding-fit-v1.2.0/tools/coding_gpu#cache-precision) on the 74 builds, both tested versions defaulted to F16 keys and values. A benchmark run may override those settings.
3. [Estimate time for a coding task](https://paul-cch.github.io/which-gguf/llama-bench/#task=ISTA-DASLab%2FMuse-Glimmer-1.5-30B-GSQ-RCO-GGUF%3AIQ2_XS). Enter a generation speed to see how long it would take to write the mean DeepSWE output. There are matching Pi token counts for all 74 builds. [Method, limits and a local benchmark](tools/llama_bench/)
4. [Download the offline pages and the Python tool](https://github.com/paul-cch/which-gguf/releases/tag/coding-fit-v1.2.0). The GPU and timing pages can retrieve the pinned OpenEvals results on request. Memory estimates, local speed charts and the log reader work offline.

The [coding comparison](https://paul-cch.github.io/which-gguf/coding-models/) uses its own [23 pinned repositories](data/coding-sources.tsv). After building the planner as above, run these from the project root.

```sh
python3 tools/coding.py
node --test tests/coding.test.js
```

This rebuilds [1,776 memory plans](docs/coding-models/plans.json) for the 74 scored llama.cpp combinations listed in the [26 December OpenEvals snapshot](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard/tree/497784eade9e6d78981d7e984f1685b213d29513). The memory test checks each build at 32K F16 against [llama-fit-params b13638](data/coding-fit-print.csv). That tool reports whole MiB and omits the CPU repacking buffer from its model column. The plan includes that buffer.

[OpenEvals' launcher](https://github.com/NielsRogge/harbor-hf-jobs/blob/d6dac6759e9f3acd0f46a48ee8db04caea0e8269/scripts/gpu_queue.py#L59-L60) selects a separate BF16 n-gram table for the eight ISTA-DASLab Qwen4 builds. The planner uses its expected second-shard filename. The command passes the original path explicitly with `--ple`. Inkling's four root GGUFs have the same SHA-256 values as the mainline copies used in the launcher.

[DeepSeek UD-IQ2_XXS](https://paul-cch.github.io/which-gguf/coding-models/#memory=320&reserve=10&q=DeepSeek&pair=unsloth/DeepSeek-V4.1-Flash-1214-GGUF:UD-IQ2_XXS) needs 62.86 GiB more RAM than Unsloth’s UD-IQ1_S in the 32K F16 CPU plan. Its lead on shared tasks was 0.23 points. The 95% interval runs from −2.94 to +3.39. The [OpenEvals recipe](https://github.com/NielsRogge/harbor-hf-jobs/blob/20ac2ffd2d1b90e51ede54630d1c822440e68c1b/harbor_hf/models.yaml#L513-L523) uses a separate IQ4_NL table for all three ISTA-DASLab builds. See [the file comparison and measurements](tools/deepseek/iq4-reuse.md).

The memory comparison fetches `tb21.json`, `index.json`, `tb41.json`, `ple.json` and `ties.json` directly from the pinned Space and [checks all five digests](docs/coding-models/ranking.js). It matches our plans by repository and quantization. The combined index averages DeepSWE and Terminal-Bench 2.1 with equal weight. Each benchmark averages the available rewards for each task before it averages over graded tasks. Infrastructure failures can leave a task ungraded. A model that runs out of time, context or output gets a zero. Twenty-eight builds have grades on all 201 tasks. We leave out the five runs the combined table lists as incomplete.

The [paired comparisons](https://paul-cch.github.io/which-gguf/coding-models/#pair=unsloth/Muse-Glimmer-1.5-30B-GGUF:Q8_0) use OpenEvals’ published `vs_next_same_base` pairs from the full ranking. The paired bootstrap resamples the tasks graded by both entries together, 10,000 times per benchmark. This restriction can give a different gap from subtracting the individual scores. Of 54 pairs, 22 use the same repository and 49 have a 95% interval that includes zero. That does not establish equivalence. There is no adjustment for multiple comparisons.

The [4.1 comparison](https://paul-cch.github.io/which-gguf/coding-models/#metric=tb41) keeps 50 published scores for the same model labels, repositories, quantizations and Pi harness. Extra runs with a different reasoning setting stay separate. The default requires at least one result on each of 50 tasks and no second attempt in progress. That leaves 36 builds. A zero score still counts as a result.

For [Physical Engineering’s Last Exam](https://paul-cch.github.io/which-gguf/coding-models/#metric=ple), 36 scores match the exact model label and the repository and quantization in the run name. Of these, 34 cover all 29 development tasks. [Eight builds](https://paul-cch.github.io/which-gguf/coding-models/#metric=ple&common=1&all=1) have complete results across all four tests. Use that filter to hold the candidate list constant while changing the ranking.

These matches establish labels only. The public board does not establish that each benchmark ran on the exact file revision pinned here. There are no benchmark scores in the memory index. [OpenEvals explains its hardware, scoring and intervals](https://openevals-local-llm-leaderboard.static.hf.space/methodology.html).

## Contributing and reuse

[Report a mismatch or suggest a model](https://github.com/paul-cch/which-gguf/issues/new). Include a public file link, context, cache type, backend, llama.cpp build and the memory figure you compared. Omit private prompts, credentials and local paths.

Code is [MIT](LICENSE). The original numerical index is [CC0](data/LICENSE.md). The [speed measurements and comparisons](https://huggingface.co/datasets/paulccg/llama-bench-pairs#credit-and-reuse) are CC BY 4.0. Inter and IBM Plex Mono use the [SIL Open Font License](docs/fonts). See the [browser engine notices](docs/engine-licenses.txt) for llama.cpp, Emscripten and linked libraries. The original publishers retain their model terms. This repository distributes no weights.
