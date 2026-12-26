---
pretty_name: "Which GGUF? Local LLM memory plans"
license: cc0-1.0
size_categories:
  - 1M<n<10M
tags:
  - gguf
  - context-length
  - llama-cpp
  - gpu-offload
  - apple-silicon
  - metal
  - unified-memory
  - mixture-of-experts
  - local-llm
  - quantization
  - kv-cache
  - perplexity
  - winogrande
  - wikitext
  - multi-token-prediction
  - speculative-decoding
  - inference
  - vram
  - memory
  - mixed-precision
  - mmproj
  - vision-encoder
  - chat-template
  - tool-calling
  - nemochonk
  - ollama
  - sha256
  - engram
configs:
  - config_name: default
    default: true
    data_files:
      - split: train
        path: data/gguf.parquet
  - config_name: apple_metal
    data_files:
      - split: train
        path: data/apple_metal.parquet
  - config_name: qwen4_expert_windows
    data_files:
      - split: train
        path: data/qwen4_expert_windows.parquet
  - config_name: qwen4_expert_layers
    data_files:
      - split: train
        path: data/qwen4_expert_layers.parquet
  - config_name: moe_plans
    data_files:
      - split: train
        path: data/moe_plans.parquet
  - config_name: context_grid
    data_files:
      - split: train
        path: data/context_grid.parquet
  - config_name: context_loaded
    data_files:
      - split: test
        path: data/context_loaded.parquet
  - config_name: scoring_memory
    data_files:
      - split: test
        path: data/scoring_memory.parquet
  - config_name: tensor_layouts
    data_files:
      - split: train
        path: data/tensor_layouts.parquet
  - config_name: expert_timings
    data_files:
      - split: test
        path: data/expert_timings.parquet
  - config_name: tensor_types
    data_files:
      - split: train
        path: data/tensor_types.parquet
  - config_name: gguf_files
    data_files:
      - split: train
        path: data/gguf_files.parquet
  - config_name: ollama_layers
    data_files:
      - split: train
        path: data/ollama_layers.parquet
  - config_name: gguf_cross_reuse
    data_files:
      - split: train
        path: data/gguf_cross_reuse.parquet
  - config_name: gguf_reuse
    data_files:
      - split: train
        path: data/gguf_reuse.parquet
  - config_name: gguf_tables
    data_files:
      - split: train
        path: data/gguf_tables.parquet
  - config_name: gguf_switches
    data_files:
      - split: train
        path: data/gguf_switches.parquet
  - config_name: mtp_builds
    data_files:
      - split: train
        path: data/mtp_builds.parquet
  - config_name: mtp_drafts
    data_files:
      - split: train
        path: data/mtp_drafts.parquet
  - config_name: mtp_plans
    data_files:
      - split: train
        path: data/mtp_plans.parquet
  - config_name: vision
    data_files:
      - split: train
        path: data/vision.parquet
  - config_name: vision_plans
    data_files:
      - split: train
        path: data/vision_plans.parquet
  - config_name: cache_mixed_plans
    data_files:
      - split: train
        path: data/cache_mixed_plans.parquet
  - config_name: three_codes
    data_files:
      - split: test
        path: data/three_codes.parquet
  - config_name: three_codes_counts
    data_files:
      - split: test
        path: data/three_codes_counts.parquet
  - config_name: matched_cache
    data_files:
      - split: test
        path: data/matched_cache.parquet
  - config_name: winogrande_cache
    data_files:
      - split: test
        path: data/winogrande_cache.parquet
  - config_name: kv_choices
    data_files:
      - split: test
        path: data/kv_choices.parquet
  - config_name: kv_choices_mixed
    data_files:
      - split: test
        path: data/kv_choices_mixed.parquet
  - config_name: qwen4_ple_answers
    data_files:
      - split: test
        path: data/qwen4_ple_answers.parquet
  - config_name: tool_history
    data_files:
      - split: test
        path: data/tool_history.parquet
  - config_name: coding_offload
    data_files:
      - split: train
        path: data/coding_offload.parquet
  - config_name: coding_cache
    data_files:
      - split: train
        path: data/coding_cache.parquet
  - config_name: qwen4_batching
    data_files:
      - split: test
        path: data/qwen4_batching.parquet
  - config_name: large_cache
    data_files:
      - split: test
        path: data/large_cache.parquet
  - config_name: cache_controls
    data_files:
      - split: test
        path: data/cache_controls.parquet
  - config_name: mixed_cache
    data_files:
      - split: test
        path: data/mixed_cache.parquet
  - config_name: cache_quality
    data_files:
      - split: test
        path: data/cache_quality.parquet
  - config_name: cascade_files
    data_files:
      - split: train
        path: data/cascade-3-files.parquet
  - config_name: cascade_prompts
    data_files:
      - split: test
        path: data/cascade-3-prompts.parquet
  - config_name: cascade_plans
    data_files:
      - split: train
        path: data/cascade-3-plans.parquet
  - config_name: cascade_tensors
    data_files:
      - split: train
        path: data/cascade-3-tensors.parquet
  - config_name: nemo_prompts
    data_files:
      - split: test
        path: data/nemo_prompts.parquet
  - config_name: nemo_plans
    data_files:
      - split: train
        path: data/nemo_plans.parquet
  - config_name: nemo_vision
    data_files:
      - split: train
        path: data/nemo_vision.parquet
  - config_name: glimmer_plans
    data_files:
      - split: train
        path: data/glimmer_plans.parquet
  - config_name: glimmer_vision
    data_files:
      - split: train
        path: data/glimmer_vision.parquet
  - config_name: glimmer_features
    data_files:
      - split: test
        path: data/glimmer_features.parquet
  - config_name: glimmer_chartqa
    data_files:
      - split: test
        path: data/glimmer_chartqa.parquet
  - config_name: qwen4_chartqa
    data_files:
      - split: test
        path: data/qwen4_chartqa.parquet
  - config_name: qwen4_features
    data_files:
      - split: test
        path: data/qwen4_features.parquet
---

# Which GGUF?

**Which model file fits in memory at the context length you need?** Look up 46,032 llama.cpp CPU plans and 46,032 Apple M3 Metal plans for 2,185 GGUF builds. Each row links a real file or shard set to a context length and cache type.

[Try the interactive picker](https://huggingface.co/spaces/paulccg/which-gguf) · [Check a GGUF outside this dataset](https://paulccg-which-gguf.static.hf.space/inspect.html) · [Download Parquet](https://huggingface.co/datasets/paulccg/which-gguf/resolve/main/data/gguf.parquet) · [Source and reproduction](https://github.com/paul-cch/which-gguf)

**[Browse 51 tables locally](https://paul-cch.github.io/which-gguf/data/)**. The 26 December 2026 snapshot contains 2,810,511 rows. Filter by column, inspect a full record or copy the matching DuckDB query. [Offline browser](https://github.com/paul-cch/which-gguf/releases/download/coding-fit-v1.2.0/gguf-data.html) · [Parquet and SQL, 16.10 MB ZIP](https://github.com/paul-cch/which-gguf/releases/download/coding-fit-v1.2.0/which-gguf-data.zip) · [Table directory](https://github.com/paul-cch/which-gguf/releases/download/coding-fit-v1.2.0/tables.csv)

**[Can I reuse my GGUF table?](https://paul-cch.github.io/which-gguf/reuse/)** Check a Qwen4 or DeepSeek 1214 file against [1,054 verified switches](https://huggingface.co/datasets/paulccg/which-gguf/viewer/gguf_switches/train).

Query the index from your terminal with the [hf gguf community extension](https://github.com/paul-cch/hf-gguf). It downloads the small, checksum-verified indexes and keeps the query local. Add `--cached` to filter for complete model downloads on your own machine.

```sh
hf extensions install paul-cch/hf-gguf
hf gguf unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M -m 16 -c 128K --kv q8_0 --json
```

## Choose a table

For a 16 GiB laptop, [these 64 CPU plans](https://paul-cch.github.io/which-gguf/data/#example=laptop) leave 3 GiB free with 32K context, F16 KV and Q4_K_M weights. For separate memory pools, [these 1,440 plans](https://paul-cch.github.io/which-gguf/data/#example=split) fit 7 GiB of VRAM and 20 GiB of system RAM across 296 builds. The split uses software Vulkan. It estimates allocations only.

If a Hub preview is still being prepared, use the [browser](https://paul-cch.github.io/which-gguf/data/) or [open the Parquet files](https://huggingface.co/datasets/paulccg/which-gguf/tree/main/data). The browser checks the selected file against its SHA-256 digest and works without the Hub preview.

**[Which coding models fit my GPU?](https://paul-cch.github.io/which-gguf/coding-models/split/)** Start with [145,530 layer placements](https://huggingface.co/datasets/paulccg/which-gguf/viewer/coding_offload/train). To see the key and value formats that llama.cpp reported, open [592 CPU cache checks](https://huggingface.co/datasets/paulccg/which-gguf/viewer/coding_cache/train) or [read your own log locally](https://paul-cch.github.io/which-gguf/coding-models/cache/#read).

**[Which GGUFs fit on my Mac?](https://paul-cch.github.io/which-gguf/mac/)** Compare different amounts of unified memory or [filter the Apple M3 table](https://huggingface.co/datasets/paulccg/which-gguf/viewer/apple_metal/train). At 32K context with 4 GiB kept free and files labelled 4-bit or higher, 59 of 115 names fit a 16 GiB budget with F16. With Q8_0 the count rises to 63. For example, Unsloth’s Qwen3-14B IQ4_XS falls from 13,002 to 10,685 MiB on the same file.

**[How much VRAM does `-ncmoe` save?](https://paul-cch.github.io/which-gguf/moe/layers/)** Inspect expert placement by block. In 33 of 55 Qwen4 builds, all 120 routed main-model tensors started on the host with software Vulkan. [Compare two backends](#cpu-expert-layers).

**[Which MoE models fit across RAM and VRAM?](https://paul-cch.github.io/which-gguf/moe/)** In the software Vulkan plans, 296 of 614 builds fit 7 GiB of VRAM and 20 GiB of RAM at 32K context with F16 keys and values. [Query both budgets](#split-a-model-across-gpu-and-ram) or [compare the two context lengths](https://github.com/paul-cch/which-gguf/tree/main/tools/moe).

**[How much context fits in RAM?](https://paul-cch.github.io/which-gguf/context-length/)** Check CPU plans every 256 tokens using up to nine cache pairs. On Glimmer UD-IQ3_XXS with 16 GiB and 3 GiB kept free, switching from F16 to Q8 keys and Q4 values lifts the planned chat window from 51,968 tokens to 133,376. [Query the measurements](#context-length-and-peak-memory) or [compare the real chat and scoring runs](https://paul-cch.github.io/which-gguf/context-length/#measured-scoring).

**[Does your Cascade 3 GGUF add an extra token?](https://paul-cch.github.io/which-gguf/cascade-3/)** All 127 builds we checked put `<s>` before the first message. With [NVIDIA’s launch option](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/discussions/17#6b2c487841bdb9e44b5883d4), all 4,572 prompt checks matched. [Check your file offline](https://github.com/paul-cch/which-gguf/releases/tag/cascade-v1.0) or [see why Q6_K saves only 32 MB over Q8_0](https://paul-cch.github.io/which-gguf/cascade-3/#compare).

**[Three codes in a million tokens](https://paul-cch.github.io/which-gguf/recall/)**. Loyal Puli 1.5 answered exactly at four input lengths. The 1M test peaked at 21.242 GB of PyTorch allocation. See [the four runs and 28 token counts](#three-codes-in-a-million-tokens). Powered by Loyal Puli 1.5 by [Loyal](https://loyal.ai).

**[Does a smaller KV cache change the answer?](https://paul-cch.github.io/which-gguf/kv-precision/)** Compare 81,840 next-token predictions on two text models and 1,267 separate two-choice questions on Qwen4. See the [passage scores](#same-endings-at-2k-and-16k) or [save the offline reader](https://github.com/paul-cch/which-gguf/releases/tag/kv-precision-v1.0.0).

**[Q8 keys or Q8 values?](https://paul-cch.github.io/which-gguf/kv-cache/)** On Qwen2.5 0.5B Instruct, Q8 keys and Q4 values gave a perplexity of 12.53. Swapping them raised it to 114.87. Both used 10.50 MiB of context memory. [See the six models](https://paul-cch.github.io/which-gguf/kv-cache/#six) or [check the memory cost for your own GGUF](https://paul-cch.github.io/which-gguf/kv-cache/#budget).

**[What changes between two GGUFs?](https://paul-cch.github.io/which-gguf/gguf-diff/)** The Q8 download of Unsloth’s NemoChonk Nano adds 4.64 GB. All of it comes from 394 tensors switching from Q8_0 to BF16. The routed experts use MXFP4 in both files. Compare 2,185 builds, open a public Hugging Face URL or [check two files offline](https://github.com/paul-cch/which-gguf/releases/download/gguf-diff-v1.1/gguf-diff.html).

**[Which GGUF is this file or Ollama ID?](https://huggingface.co/spaces/paulccg/ollama-gguf-finder)** Drop a file into GGUF ID or paste an ID from `ollama list`. The check runs locally. If you’re switching quantization, [compare the two downloads](https://paul-cch.github.io/which-gguf/identify/#reuse?repo=unsloth%2FDeepSeek-V4.1-Flash-1214-GGUF%40d84dcdef7b153330554f89c54070152486b12b8f&have=Q8_0%2FDeepSeek-V4.1-Flash-1214-Q8_0-00001-of-00009.gguf&want=UD-Q8_K_XL%2FDeepSeek-V4.1-Flash-1214-UD-Q8_K_XL-00001-of-00009.gguf) first. Two DeepSeek V4.1 Flash builds share eight of nine files, totalling 305.62 GB. The [MXFP8 table in UD-Q8_K_XL](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/blob/d84dcdef7b153330554f89c54070152486b12b8f/engram/README.md#mxfp8-note) needs a replacement for stock llama.cpp.

**[Which DeepSeek V4.1 Flash file can I skip?](https://huggingface.co/spaces/paulccg/deepseek-v4-1-flash-gguf)** Keep eight parts of [Unsloth’s 1214 Q4 build](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/d84dcdef7b153330554f89c54070152486b12b8f/UD-Q4_K_XL). Replace the Q8_0 lookup table with IQ4_NL and the download drops from 506.85 to 408.54 GB. The table loses precision. The other weights stay the same.

The DeepSeek sweep is a separate CSV in the calculator Space. [Download 1,584 CPU plans for 11 builds and six tables](https://huggingface.co/spaces/paulccg/deepseek-v4-1-flash-gguf/resolve/v1.1/deepseek-1214.csv) · [Reproduce the measurements](https://github.com/paul-cch/which-gguf/blob/main/tools/deepseek/replay.md).

**What’s actually in a four-bit file?** The [tensor_types subset](https://huggingface.co/datasets/paulccg/which-gguf/viewer/tensor_types/train) groups 1,209,147 tensor entries by their on-disk encoding. Across 117 builds labelled Q4_K_M, the median share of tensor bytes stored as Q4_K was 70.85%.

**[Does this GGUF have MTP?](https://paul-cch.github.io/which-gguf/mtp/)** Find embedded prediction blocks and companion draft files. Check the memory cost of speculative decoding in [84,720 CPU plans](https://huggingface.co/datasets/paulccg/which-gguf/viewer/mtp_plans/train).

**Gemma 4 memory correction.** If you saved the v1.5.0 MTP table or offline tools, [get v1.5.1](https://github.com/paul-cch/which-gguf/releases/tag/v1.5.1). The old table reserved a full cache for sliding-window layers. The corrected plans use llama-server’s default window. The text picker already used that setting.

**[What changes when you compress the KV cache?](https://paul-cch.github.io/which-gguf/cache-vs-weights/#quality)** In 172,032 next-token predictions, Q8 stayed closest to the F16 cache on all six small models. With Q4 cache the top choice changed 63.9% of the time on Qwen2.5 0.5B and 6.5% on Qwen3.5 0.8B. [Compare the trade-off at your RAM budget](https://paul-cch.github.io/which-gguf/cache-vs-weights/?test=Qwen2.5-0.5B-Instruct&free=50&prefix=all#quality-panel).

**[Can Mistral 5 Nano see your tools?](https://huggingface.co/spaces/paulccg/mistral-5-nano-gguf-check)** Seven of 31 GGUF builds left out the weather function. Check your file locally, get the 4,959-byte template and [plan RAM up to 1M tokens](https://paul-cch.github.io/which-gguf/mistral-5-nano/#memory).

**[How much memory does Glimmer need at 256K?](https://paul-cch.github.io/which-gguf/muse-glimmer/)** Explore 7,080 plans for Muse Glimmer 1.5 30B up to 1M context, including mixed Q8/Q4 KV and DFlash-2. Add a vision file from 42 measured settings.

**[Does Q8 vision change Glimmer’s chart answers?](https://paul-cch.github.io/which-gguf/muse-glimmer/?a=q8&b=bf16#answers)** Compare [600 scores](https://huggingface.co/datasets/paulccg/which-gguf/viewer/glimmer_chartqa/test) on 100 questions. Switching from BF16 to Q8_0 changed six answers. Switching to Q4_K_M changed ten.

**How much RAM will images add?** [Open the vision calculator](https://paulccg-which-gguf.static.hf.space/vision.html) or query [234,984 combined CPU plans](https://huggingface.co/datasets/paulccg/which-gguf/viewer/vision_plans/train) for 941 text builds and 171 matching vision files. The plans include the image encoder and any change to the text buffers.

**Do smaller vision files change the answers?** [Explore the 300 ChartQA scores](https://paul-cch.github.io/which-gguf/qwen4-vision/#answers). The 469 and 586 MiB Q8 projectors agreed on 94 of 100 questions. Six answers changed.

## Apple silicon

[`apple_metal`](https://huggingface.co/datasets/paulccg/which-gguf/viewer/apple_metal/train) uses the same files, contexts and three KV formats as the default CPU table. Join on `repo_id`, `quant`, `revision`, `context_tokens` and `kv_type`. We ran the llama.cpp memory planner on Apple M3 with `-ngl all -dev MTL0 -fa on -b 512 -ub 128 -t 2`. It used the default repacking policy. No weights or inference were needed.

* `upper_mib` equals `metal_self_mib + host_self_mib + 2`. The two totals share one memory pool and each truncates to a whole MiB. The extra 2 MiB bounds that rounding error. It leaves out runtime overhead. Allow space for macOS and your other apps.
* `metal_*` and `host_*` give each row’s model, context, compute and overall allocations in whole MiB. The individual fields round down separately. Compare the overall allocations when deciding whether a file fits.
* `plan_bytes` sums the standard plan’s six allocations before rounding. `chat_bytes` limits the planner to one output per batch. `plan_minus_chat_bytes` gives the difference. Compare `metal_compute_bytes` and `host_compute_bytes` with `chat_metal_compute_bytes` and `chat_host_compute_bytes` to see where it comes from. The model and context buffers stayed the same.
* `cpu_total_bytes` is the Linux CPU plan. `upper_minus_cpu_bytes` subtracts it from the Metal upper estimate after converting to bytes. Hardware, runtime and compiler differ.
* `llama_build` and `llama_cpp` identify the Metal executable. We used b13368 for 2,177 builds and b13638 for the eight NemoChonk builds. `cpu_llama_cpp` identifies the separate CPU planner revision.
* The 46,032 rows represent 42,966 direct planner runs on 2,034 distinct layouts. `layout_sha256` identifies matching sizing headers and tensor payload lengths across all parts. `measured_as` gives the build we ran. Identical layouts can have different underlying weights.

The [offline table](https://huggingface.co/datasets/paulccg/which-gguf/resolve/main/apple-metal.json.gz) contains the eight whole-MiB fields followed by `plan_bytes` and `chat_bytes`. In [nine SmolLM2 server runs](https://huggingface.co/datasets/paulccg/which-gguf/blob/main/verification/apple-metal-loaded.json), the standard plan exceeded the server’s reported buffer totals by 18–24 MiB. The one-output plan reduced the gap to 1–3 MiB. This checks one small model, without vision or a speculative draft.

[Replay instructions](https://github.com/paul-cch/which-gguf/tree/main/tools/metal) · [261 version comparisons](https://huggingface.co/datasets/paulccg/which-gguf/blob/main/verification/apple-metal-controls.csv)

## Coding models and KV formats

[The 26 December comparison](https://paul-cch.github.io/which-gguf/coding-models/) matches repository and quantization labels for 74 GGUF builds in the [OpenEvals snapshot](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard/tree/497784eade9e6d78981d7e984f1685b213d29513). Both tables here contain independent llama.cpp plans. The comparison loads scores from OpenEvals separately. We cannot confirm every file revision or serving flag used by the benchmark.

[`coding_offload`](https://huggingface.co/datasets/paulccg/which-gguf/viewer/coding_offload/train) records one allocation plan per build, KV format, context, layer count and cache placement. Each of the 74 builds has F16, Q8_0 and Q4_0 plans. With `no_kv_offload=false` the cache follows the layers at six lengths from 2,048 to 65,536 tokens. With `no_kv_offload=true` the CPU handles the cache and attention at those lengths plus 131,072 and 262,144. Include this field when joining rows. [Show both settings for one file](https://paul-cch.github.io/which-gguf/data/#example=kvram). Each group covers every layer count from zero through the last prediction block, `all` and, for routed experts, `all` with `cpu_moe` set. `gpu_layers` records the requested `-ngl` value. Some weights can stay on the host even when you request all layers.

Use `gpu_bytes` and `host_bytes` as separate limits. Each sums that side’s weights, context and compute. `lazy_bytes` are already included. `external_table` names a file loaded with `--ple`. The plans use llama.cpp b13638 on software Vulkan, one sequence, Flash Attention, 512 batch tokens, 128 microbatch tokens and repacking off. These are allocation estimates. A physical GPU and a different backend can change the split. [Compare the layers](https://paul-cch.github.io/which-gguf/coding-models/split/) or [run the checker](https://github.com/paul-cch/which-gguf/tree/coding-fit-v1.2.0/tools/coding_gpu#check-your-own-gpu).

[`coding_cache`](https://huggingface.co/datasets/paulccg/which-gguf/viewer/coding_cache/train) checks 262,144-token contexts with the CPU planner. For every GGUF, we compared b13638 with b13119 or, for four NemoChonk files, b13464. `cache_k` and `cache_v` are the requests, with `default` meaning both flags were omitted. `reported_k` and `reported_v` come from verbose logs. Every default gave F16 for both. Log labels can describe shared storage, including zero separate value bytes.

`context_mib` is the integer CLI reading. `context_bytes` comes from the matching CPU plan at [5c9cd37](https://github.com/ggml-org/llama.cpp/tree/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098). It rounds down to the same MiB. `kv_mib` and `recurrent_mib` sum rounded entries in `cache_lines`. Other buffers can make the context larger. [Inspect an example](https://paul-cch.github.io/which-gguf/coding-models/cache/) · [Methods and scripts](https://github.com/paul-cch/which-gguf/tree/coding-fit-v1.2.0/tools/coding_gpu#cache-precision).

## CPU expert layers

[`qwen4_expert_windows`](https://huggingface.co/datasets/paulccg/which-gguf/viewer/qwen4_expert_windows/train) has 6,693 plans on Apple M3 and Mesa lavapipe with llama.cpp b13368. Both cover CPU expert counts 0 through 40 at 32K with Q8_0. Other windows cover selected settings. The 256K rows are Metal only. The driver and operating system matter.

[`qwen4_expert_layers`](https://huggingface.co/datasets/paulccg/which-gguf/viewer/qwen4_expert_layers/train) has 47,355 software Vulkan plans with llama.cpp b13638. It covers 55 builds, 41 placements, three KV types and seven windows from 2K to 128K. `device_mask` records three digits per block in gate, up, down order. A `1` is on the device. We checked placement before creating the 21 contexts for each build and count. The first `n_cpu_moe` blocks have a CPU expert override. `requested_expert_bytes` sums their routed weights. `moved_expert_bytes` gives the actual change in planned model memory compared with count zero. [Method, limitations and reproduction](https://github.com/paul-cch/which-gguf/blob/main/tools/moe/experts.md)

## Split a model across GPU and RAM

[`moe_plans`](https://huggingface.co/datasets/paulccg/which-gguf/viewer/moe_plans/train) has **102,789 rows** for 614 GGUF builds from 46 repositories. Each row gives the device and host buffers for one build, context, KV type and expert cache request. The [smaller archive](https://huggingface.co/datasets/paulccg/which-gguf/resolve/main/moe/plans.json.gz) stores 100,539 plans, one per shared `plan_group` and setting. See [the file list](https://huggingface.co/datasets/paulccg/which-gguf/blob/main/verification/moe-builds.csv) and [414 CLI checks](https://huggingface.co/datasets/paulccg/which-gguf/blob/main/verification/moe-cli.csv).

The plans use llama.cpp b13638 with one software Vulkan device, `--cpu-moe --no-repack -ngl all`, Flash Attention, 512 batch tokens and 128 microbatch tokens. A 0 MiB request keeps the routed weights on the CPU. A nonzero request puts copies of some experts on the GPU. The context column counts those copies and the KV cache. `expert_bytes` counts physical routed tensors on disk, including any unused prediction blocks. Actual devices can allocate differently. These plans cannot predict speed, peak memory or output quality.

To find the largest tested request within both budgets, skip any row with a `warning`. A partial warning means that the requested cache could not cover some groups of experts. `device_change_bytes` compares against the same file at the same context and precision with the expert cache off.

```python
from datasets import load_dataset

rows = load_dataset("paulccg/which-gguf", "moe_plans", revision="v1.8.0", split="train", streaming=True)
best = {}
for r in rows:
    if r["context_tokens"] != 32768 or r["kv"] != "f16" or r["warning"]:
        continue
    if r["device_bytes"] > 7 * 2**30 or r["host_bytes"] > 20 * 2**30:
        continue
    key = r["repo_id"], r["quant"]
    best[key] = max(best.get(key, 0), r["requested_mib"])

print(len(best))  # 296 builds
print(best["unsloth/Inkling-2-Mini-GGUF", "UD-IQ4_XS"])  # 4096 MiB
```

[Download Parquet](https://huggingface.co/datasets/paulccg/which-gguf/resolve/main/data/moe_plans.parquet) · [Reproduce the plans](https://github.com/paul-cch/which-gguf/tree/v1.8.0/tools/moe) · [Check a physical GPU](https://huggingface.co/spaces/paulccg/llama-cpp-gguf-vram-calculator)

## Context length and peak memory

| Subset | Rows | Each row describes |
|---|---:|---|
| [context_grid](https://huggingface.co/datasets/paulccg/which-gguf/viewer/context_grid/train) | 584,607 | One native plan at one length for one GGUF and one pair of key and value formats, with chat and batch compute bytes |
| [context_loaded](https://huggingface.co/datasets/paulccg/which-gguf/viewer/context_loaded/test) | 18 | One real llama-cli launch at 6,400 tokens, with measured peak RSS and the displayed buffer sizes |
| [scoring_memory](https://huggingface.co/datasets/paulccg/which-gguf/viewer/scoring_memory/test) | 15 | Three process peaks on the same weights, text and context with the released, rebuilt and streaming scorers |

The [native table](https://huggingface.co/datasets/paulccg/which-gguf/resolve/main/data/context_grid.parquet) covers 2,185 builds. For each of 91 groups we measured a complete grid on one representative file. We also checked up to four lengths on each remaining build. We found 26 builds with different chat compute buffers and measured every length on those files too.

Use rows where `representative` or `build_specific` is true for a complete sweep. The other rows are spot checks. A maximum over those checks can understate how many tokens fit. The [calculator](https://paul-cch.github.io/which-gguf/context-length/) and [CLI](https://github.com/paul-cch/which-gguf/blob/main/which_gguf_context.py) use each file’s own model bytes and the appropriate complete series from the [compressed index](https://huggingface.co/datasets/paulccg/which-gguf/resolve/main/context-length/plans.json).

For example, find the longest planned chat window on each file with a complete series. The budget below leaves 3 GiB free on a 16 GiB machine. Check every row because a longer context can sometimes shrink the compute buffer.

```python
from datasets import load_dataset

rows = load_dataset("paulccg/which-gguf", "context_grid", split="train", streaming=True)
longest = {}
for r in rows:
    if not (r["representative"] or r["build_specific"]):
        continue
    if r["chat_total_bytes"] <= 13 * 2**30:
        key = (r["repo_id"], r["revision"], r["quant"], r["key_type"], r["value_type"])
        longest[key] = max(longest.get(key, 0), r["context_tokens"])
print(sorted(longest.items())[:5])
```

1. `total_bytes` counts model, context and batch compute. The model figure includes repacked weights. Context includes any rotation matrices and recurrent state.
2. `chat_total_bytes` uses `chat_compute_bytes` in place of batch compute and adds one output row of `4 * vocab_tokens` bytes. The window includes the prompt and the reply.
3. `scoring_total_bytes` adds `batch_output_bytes` and `copied_logits_bytes` to `total_bytes`. The stock llama-perplexity b13638 scorer keeps half a window of scores for one chunk with default stride. It reserves twice the copied amount in virtual memory.

The [18 launches](https://huggingface.co/datasets/paulccg/which-gguf/resolve/main/verification/context-loaded.csv) matched the chat plan’s displayed context and compute allocations. Peak process memory varied. The [scoring comparison](https://huggingface.co/datasets/paulccg/which-gguf/resolve/main/verification/scoring-memory.csv) tested five cases three times. On SmolLM2-135M at 8,192 tokens, scoring each batch as it arrived reduced median peak RAM from 1,222 MiB to 467 MiB. Both builds reported perplexity of 22.3733 on one chunk. These tests cover Linux CPU runs. They do not measure speed or long-context recall.

[Reproduce the native plans](https://github.com/paul-cch/which-gguf/blob/main/tools/cache_study/contexts.md) · [Check the scorer builds and measurements](https://github.com/paul-cch/which-gguf/blob/main/tools/cache_study/scoring.md).

## Reuse a Qwen4 or DeepSeek 1214 table

Part 6 of Unsloth’s DeepSeek Flash 1214 UD-IQ2_XXS contains the same Q5_K tensor as part 7 of UD-Q2_K_XL. Keeping the original table with `--ple` leaves 199.62 GB to download out of 334.79 GB. [Compare your files](https://paul-cch.github.io/which-gguf/reuse/) · [Verify one copy offline](https://github.com/paul-cch/which-gguf/releases/tag/gguf-reuse-v1.0.0) · [Method and code](https://github.com/paul-cch/which-gguf/tree/main/tools/table_reuse)

1. [gguf_tables](https://huggingface.co/datasets/paulccg/which-gguf/viewer/gguf_tables/train) lists 87 table paths from seven publishers. `file_sha256` identifies one of 44 files. `example_file_sha256` groups files with the same tensor data. It names a representative whole file. `part_number` and `part_count` come from the header and can include split information for separately named tables.
2. [gguf_switches](https://huggingface.co/datasets/paulccg/which-gguf/viewer/gguf_switches/train) has 1,054 ordered pairs of `source` and `target`. Keep `local_table`, skip `skip_path` and fetch the other `parts_needed` files at `target_revision`. `download_bytes + saved_bytes = fresh_bytes` before any other cache hits. For 651 pairs the headers differ and `identical_file` is false. All the listed pairs have identical tensor data.

We checked equalities using Hub storage metadata and byte ranges. We also streamed a complete 11.52 GB Qwen4 table and reproduced four whole-file checksums. Of 81 distinct file pairs with matching tensor shape and format, 33 differed in the first 32 KiB. We left them out. Nine DeepSeek 1017 tables also differed from their 1214 counterparts.

Each listed switch matched the original host allocation columns with and without repacking in llama.cpp b13638. The checks used real headers in sparse files at 32K with an F16 cache. The `host_*_mib` fields give the `--no-repack` plan. The `repack_host_*_mib` fields record what the planner printed with repacking on and can omit extra repacking buffers. These checks cover model layout. They do not measure peak memory, speed or generated answers.

## Find the original file or compare split downloads

The [offline checker](https://huggingface.co/spaces/paulccg/ollama-gguf-finder) reads local files in small chunks. The four tables behind it use public file metadata and registry manifests from 23 December 2026.

| Subset | Rows | Each row describes |
| --- | ---: | --- |
| [gguf_files](https://huggingface.co/datasets/paulccg/which-gguf/viewer/gguf_files/train) | 23,926 | One path, pinned Hub revision, SHA-256, byte length and any split numbering |
| [ollama_layers](https://huggingface.co/datasets/paulccg/which-gguf/viewer/ollama_layers/train) | 263 | A model, projector or draft layer for one of 216 Ollama tags |
| [gguf_cross_reuse](https://huggingface.co/datasets/paulccg/which-gguf/viewer/gguf_cross_reuse/train) | 9,193 | Two complete sets in different repositories with at least one identical part |
| [gguf_reuse](https://huggingface.co/datasets/paulccg/which-gguf/viewer/gguf_reuse/train) | 10,657 | Two complete numbered downloads at the same revision and the bytes they share |

For example, find the GGUF behind `qwen3-embedding:0.6b` by joining on both the full layer checksum and the length. The 12-character ID from `ollama list` refers to the manifest. Each file inside has its own checksum.

```python
from datasets import load_dataset

def rows(name):
    return load_dataset("paulccg/which-gguf", name, revision="gguf-id-v1.0", split="train")

layers = {(r["sha256"], r["file_bytes"]) for r in rows("ollama_layers")
          if r["tag"] == "qwen3-embedding:0.6b" and r["role"] == "model"}
for f in rows("gguf_files"):
    if (f["sha256"], f["file_bytes"]) in layers:
        print(f["repo_id"], f["revision"], f["path"])
```

The result is [Qwen3-Embedding-0.6B-Q8_0.gguf](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF/blob/370f27d7550e0def9b39c1f16d3fbaa13aa67728/Qwen3-Embedding-0.6B-Q8_0.gguf). Of 190 distinct layers, 11 appear in this sample of 1,124 Hub repositories. Tags and repository contents can change.

Across repositories, we found 9,193 matches out of 1,107,603 pairs. Nine pairs shared every file. The table stores matches only. For two complete sets in different repositories, look up the pinned first parts in either order. The `shared_sha256` list identifies the files to check locally. [Try the Qwen4 example](https://paul-cch.github.io/which-gguf/identify/#reuse?repo=nokeepai%2FQwen4-35B-A3B-Unbound-GGUF%4079bb72667c8003422afb3da0b9c465a890a9ad2a&have=IQ2_M-Paired%2FQwen4-35B-A3B-Unbound-IQ2_M-Paired-00001-of-00002.gguf&want=UD-Q4_K_M%2FQwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf&target=unsloth%2FQwen4-35B-A3B-GGUF%403260a77d6f04ad2a5b227b1915b6a1d148140fad) or read the [coverage notes](https://github.com/paul-cch/which-gguf/tree/gguf-id-v1.1/tools/identity#what-the-tables-measure).

Of the 10,657 pairs, 1,195 share at least one complete file. To switch from A to B, `need_b_from_a` counts the bytes in B with no whole-file match in A. Download clients may reuse smaller chunks too. We excluded 72 sets with gaps in the numbering. Some publishers store a common part separately. [Selection rules, limits and reproduction](https://github.com/paul-cch/which-gguf/tree/gguf-id-v1.0/tools/identity).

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

### Next-token predictions at 8K

In a separate experiment, six small model pairs supported both Q4_K_M and Q3_K_M weights and an 8K context. Each model saw eight passages from [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext) under four settings. That gave 7,168 predictions per setting and 172,032 in total. The [576 aggregate rows](https://huggingface.co/datasets/paulccg/which-gguf/viewer/cache_quality/test) each describe one range of prefix lengths in one window.

Q8_0 cache gave the smallest mean forward KL divergence from Q4_K_M with F16 cache in all 48 model-window comparisons. Q4_0 cache raised perplexity to 11.30 times the reference on Qwen2.5 0.5B and 5.22 times on Qwen3 0.6B. The other four ratios ranged from 1.012 to 1.079. Each ratio compares the same model on the same tokens. These results cover small models on one Linux CPU build. They cannot establish chat quality or speed.

```python
from collections import defaultdict
from math import exp
from datasets import load_dataset

rows = load_dataset("paulccg/which-gguf", "cache_quality", split="test")
totals = defaultdict(lambda: [0.0, 0])
for row in rows:
    if row["quant"] == "Q4_K_M":
        pair = totals[row["repo_id"], row["kv_type"]]
        pair[0] += row["sum_nll_nats"]
        pair[1] += row["predictions"]
for (repo, kv), (nll, n) in totals.items():
    baseline, count = totals[repo, "f16"]
    assert n == count == 7168
    print(repo, kv, round(exp(nll / n - baseline / count), 4))
```

Sum the loss or KL before dividing by the total prediction count. The three prefix ranges contain different numbers of positions. Join matched settings on `repo_id`, `revision`, `window`, `input_sha256` and `prefix_from`. The table contains hashes and aggregate measurements. The original text belongs to Wikipedia contributors. See [WikiText-2 and its licenses](https://github.com/paul-cch/which-gguf/tree/main/tools/cache_study#data-credit).

[Download the CSV](https://huggingface.co/datasets/paulccg/which-gguf/resolve/main/verification/cache-study.csv) · [See the interactive results](https://paul-cch.github.io/which-gguf/cache-vs-weights/#quality) · [Read the original design](https://github.com/paul-cch/which-gguf/blob/db7fb6da79539b8f22899c71781c6bae5a409a23/tools/cache_study/README.md)

## Separate formats for keys and values

For a memory estimate, select a pinned file, context, `key_type` and `value_type` in [cache_mixed_plans](https://huggingface.co/datasets/paulccg/which-gguf/viewer/cache_mixed_plans/train). The 89,832 rows cover all six ordered pairs of different formats from F16, Q8_0 and Q4_0 on 2,135 builds. Join to the default table by repository, revision, quantization and context to compare against matching formats. The other 50 builds have matching formats only in the pinned planner. The byte counts describe planned CPU buffers.

[Mixed-cache measurements](https://huggingface.co/datasets/paulccg/which-gguf/viewer/mixed_cache/test) give the full nine settings for each of six Q4_K_M models. Each setting scores the same 8,184 next tokens within a model across eight 2K chunks of WikiText-2. The 54 runs include 441,936 scored predictions. Lower perplexity means higher geometric mean probability for the text. A change in that score does not tell us how a chat response will change.

```python
from datasets import load_dataset

rows = load_dataset("paulccg/which-gguf", "mixed_cache", split="test")
for row in rows:
    if row["repo_id"].endswith("/Qwen2.5-0.5B-Instruct-GGUF"):
        print(row["key_type"], row["value_type"], row["context_bytes"], row["ppl"])
```

`context_bytes` includes the KV buffer, rotation matrices and any recurrent state. Compare the [18 checks with full model files](https://huggingface.co/datasets/paulccg/which-gguf/blob/main/verification/mixed-loaded.csv) and [see the protocol](https://github.com/paul-cch/which-gguf/blob/main/tools/cache_study/mixed.md). The settings and scored positions differ from the 8K study above.

### Other cache formats and attention rotation

[Cache controls](https://huggingface.co/datasets/paulccg/which-gguf/viewer/cache_controls/test) adds 33 follow-up runs on three of the six small models. Join to `mixed_cache` by `repo_id`, `revision`, `file_sha256`, `input_sha256` and `context_tokens`. Each setting reuses 8,184 positions per file. `rotation_disabled=1` identifies six runs per model with `LLAMA_ATTN_ROT_DISABLE=1`. The other five add IQ4_NL, Q4_1, Q5_0 and Q5_1 settings.

With default rotation, Q8_0 keys and Q4_0 values used 59.4% less KV memory than F16 on Qwen2.5 0.5B Instruct and Qwen3 0.6B. Their perplexities rose by 1.73% and 0.44% respectively. [Try a different cutoff](https://paul-cch.github.io/which-gguf/kv-cache/#precision) or [read the study](https://github.com/paul-cch/which-gguf/blob/main/tools/cache_study/controls.md).

### Glimmer and compact Qwen4

[Large cache](https://huggingface.co/datasets/paulccg/which-gguf/viewer/large_cache/test) compares the nine key and value pairs on two larger files. The 18 settings each cover 4,092 next tokens in four 2,048-token chunks. Q8_0 keys with Q4_0 values and the reverse differed by less than 0.1% in perplexity on each file. [Compare the runs](https://paul-cch.github.io/which-gguf/kv-cache/#large) or [read the study](https://github.com/paul-cch/which-gguf/blob/main/tools/cache_study/large.md).

Use both file digests to identify the compact Qwen4 build. The second shard differs from the original in the general picker. For each row, `context_bytes` includes `key_bytes`, `value_bytes`, `rotation_bytes` and `recurrent_bytes`. The peak column is the whole process in KiB. These CPU runs used four threads with repacking off.

## Three codes in a million tokens

[three_codes](https://huggingface.co/datasets/paulccg/which-gguf/viewer/three_codes/test) has four rows, one per prompt on the original packed Puli 1.5 model. All four replies contained exactly the three codes in order, ignoring whitespace. We placed one named record near each end of the list and one in the middle. At 1,000,000 input tokens they started at offsets 50,156, 500,064 and 949,963. The offsets count from zero with the low-effort chat template.

The timer includes startup, model loading and generation on one NVIDIA A100. `peak_pytorch_gb` measures peak PyTorch allocation in decimal GB. The scorer kept no model text. The four lists use the same target codes. One synthetic lookup per length offers little evidence about performance on other tasks. Loyal advertises 131,072 positions.

[three_codes_counts](https://huggingface.co/datasets/paulccg/which-gguf/viewer/three_codes_counts/test) has 28 rows. Join on `prompt_sha256` for the same file. Each group contains the input length with Puli’s packed CUDA runner and six counts from llama.cpp b13638 on Q4_K_M files. The counts include each model’s chat template. The extra six models only tokenized the four files. Counting a file does not establish support for that length. `total_with_cap` adds 512 possible reply tokens.

Powered by Loyal Puli 1.5 by [Loyal](https://loyal.ai). [Method and code](https://github.com/paul-cch/which-gguf/blob/three-codes-v1.0.0/tools/puli/context/long.md) · [Try your own server](https://paul-cch.github.io/which-gguf/recall/#counter)

## Same endings at 2K and 16K

[matched_cache](https://huggingface.co/datasets/paulccg/which-gguf/viewer/matched_cache/test) has 80 rows. Each row covers 1,023 next-token predictions at the end of one WikiText-2 passage. For each model we kept the weights and targets fixed. We gave the model either 2,048 or 16,384 tokens in total. The five cache settings each repeat the same targets, so there are 4,092 distinct target positions per model.

Match rows on `model`, `context_tokens` and `passage` before comparing formats. Compare passages within each tokenizer. Pool perplexity by averaging the four log perplexities and taking the exponential. Sum `changed`, `gained` and `lost` to count how often the top choice changed from F16, became correct or became wrong. A change can leave both predictions wrong.

`context_bytes` includes KV, rotation and recurrent state with `--swa-full`, as used in scoring. `compact_context_bytes` gives the corresponding default CLI allocation. They differ only for Glimmer at 16K. `peak_kib` and `seconds` cover the whole four-passage run. Those fields repeat on each passage, so use them once per setting.

[winogrande_cache](https://huggingface.co/datasets/paulccg/which-gguf/viewer/winogrande_cache/test) has 28 rows. Filter to `group == "all"` for the 1,267 validation questions. The six other groups partition those questions by row number modulo six. Select a single `cache` and `reference` pair. Each changed answer is a gain or a loss because there are two options. The F16 row compares the reference to itself. Serial checks are separate. [Open each change by question](https://paul-cch.github.io/which-gguf/kv-precision/#answers=q4) · [Scoring method](https://github.com/paul-cch/which-gguf/blob/main/tools/cache_study/wino.md)

[kv_choices](https://huggingface.co/datasets/paulccg/which-gguf/viewer/kv_choices/test) has 15,204 rows. Six small models each use two weight files and the same 1,267 WinoGrande questions. Filter to one `file_id`. In `q4_vs_f16`, `lost` means F16 got the answer right and Q4 got it wrong. On `qwen3-06-q4` that happened 301 times. Another 245 went the other way. On 10,613 rows all three caches agreed and the reports omit their choice. The three correctness fields are null on these rows. Use the [file totals](https://paul-cch.github.io/which-gguf/kv-choices/summary.csv) for scores. [Explore changes](https://paul-cch.github.io/which-gguf/kv-choices/#model=qwen3-06-q4&cache=q4) · [Study design and limits](https://github.com/paul-cch/which-gguf/blob/main/tools/cache_study/choices-viewer.md)

[kv_choices_mixed](https://huggingface.co/datasets/paulccg/which-gguf/viewer/kv_choices_mixed/test) has 17,738 rows. We tested the same 1,267 questions with 12 small GGUF builds on two CPU threads and two larger builds on four. Each file has its own F16 run. Use `file_id` to select a build and `row_id` for the question number, starting at zero. Keep the results for each build separate.

`q8k_q4v` means Q8_0 keys and Q4_0 values. Read `q4k_q8v_vs_q8k_q4v` as the effect of moving Q8 from keys to values. On [Qwen2.5 0.5B Q3_K_M](https://paul-cch.github.io/which-gguf/kv-choices/#model=mixed-qwen25-05-q3&cache=pair), 221 answers became correct and 289 became wrong. Both caches used 9.75 MiB. The `_mib` fields include only the reported key and value buffers. [Filter those 510 answers](https://paul-cch.github.io/which-gguf/data/#example=keys).

The runner records which answers changed. A change tells us which cache got a two-choice question right. `changed_any` covers the three batched runs. `serial_f16_vs_batch` compares a separate single-sequence F16 run on the first 24 questions with batched F16. On 12,780 rows we cannot tell which answer the model chose, so all three correctness fields are null. Averaging the known rows alone gives a biased score. Use the [full totals](https://paul-cch.github.io/which-gguf/kv-choices/summary.csv) and check the `_tie` flags for tied scores.

[qwen4_ple_answers](https://huggingface.co/datasets/paulccg/which-gguf/viewer/qwen4_ple_answers/test) has one row per WinoGrande validation question, numbered from zero. The first four correctness flags cover IQ4_NL, Q2_0-opt, PTQ1_0 and Q1_0 with the same Qwen4 UD-IQ2_XXS first file and F16 cache. Filter `table_disagreement` for the 234 questions where the four tables differed. The last two correctness flags keep PTQ1_0 and use Q8_0 or Q4_0 cache. All six columns cover all 1,267 questions. Loading Q1_0 on demand gave identical scores. [Compare answers and peak RAM](https://paul-cch.github.io/which-gguf/qwen4-ple/answers/) · [Measurements and methods](https://github.com/paul-cch/which-gguf/blob/main/tools/engram/answers.md)

[tool_history](https://huggingface.co/datasets/paulccg/which-gguf/viewer/tool_history/test) has 2,024 text replays with llama.cpp. Each row gives the input arguments, rendered call, parsed output and template hashes. Filter `case_id` to `null` or `nullable-text-null` to see how the accepted types affect the result. [Download Parquet](https://huggingface.co/datasets/paulccg/which-gguf/resolve/main/data/tool_history.parquet) · [Check a GGUF locally](https://paul-cch.github.io/which-gguf/tool-calls/) · [Separate test with 88 generated replies](https://github.com/paul-cch/which-gguf/releases/download/tool-calls-v1.0.0/echo.csv)

[qwen4_batching](https://huggingface.co/datasets/paulccg/which-gguf/viewer/qwen4_batching/test) compares up to eight sentences together with one at a time. On one Qwen4 35B A3B build, F16 and Q4_0 each got 903 right with one slot. They disagreed on 100 questions. Filter `q4_vs_f16 == "opposite"` to find the 20 questions where switching to Q4_0 helped in one layout and hurt in the other. The 1,267 zero-based rows have six correctness columns. These are null on the 1,037 rows without a change because the public reports only identify changed answers. [Compare the layouts](https://paul-cch.github.io/which-gguf/kv-choices/batch/) · [Protocol and limits](https://github.com/paul-cch/which-gguf/blob/main/tools/cache_study/batching.md)

```python
from datasets import load_dataset

rows = load_dataset("paulccg/which-gguf", "matched_cache", split="test")
q8 = [r for r in rows if r["model"] == "qwen4"
      and r["context_tokens"] == 16384
      and r["key_type"] == r["value_type"] == "q8_0"]
print([sum(r[k] for r in q8) for k in ("changed", "gained", "lost")])
# [193, 44, 44]
```

These are measurements from llama.cpp b13638 on a Linux CPU. Four passages and short WinoGrande sentences say little about coding, chat or retrieval. Neither table includes the source texts. [Explore the results](https://paul-cch.github.io/which-gguf/kv-precision/) · [Reproduce the passage study](https://github.com/paul-cch/which-gguf/blob/main/tools/cache_study/matched.md)

## Multi-token prediction

Three tables describe text-only llama-server plans at the same pinned revisions as the main snapshot. A split set counts as one build.

| Table | Rows | How to join it |
| --- | ---: | --- |
| [mtp_builds](https://huggingface.co/datasets/paulccg/which-gguf/viewer/mtp_builds/train) | 2,185 | Use `repo_id`, `revision` and `quant` to identify a main build. |
| [mtp_drafts](https://huggingface.co/datasets/paulccg/which-gguf/viewer/mtp_drafts/train) | 77 | Match `path` to `draft_file` within the same repository and revision. |
| [mtp_plans](https://huggingface.co/datasets/paulccg/which-gguf/viewer/mtp_plans/train) | 84,720 | Add `draft_file`, `context_tokens`, `kv_type` and `draft_max` to the build key. |

The scanner found 169 builds with embedded prediction weights. A further 199 builds paired with at least one separate draft, for 557 pairs. Three Qwen3.8 Flash Next drafts labelled `shared` failed the original-header and template checks on b13638 because a token embedding was missing. The draft table records these as `missing_token_embedding`. A build marked `unconfirmed` could still have a draft in a different repository.

```python
from datasets import load_dataset

plans = load_dataset("paulccg/which-gguf", "mtp_plans", revision="v1.5.1", split="train")
for row in plans:
    if (row["repo_id"] == "ggml-org/gemma-4-E2B-it-GGUF" and row["quant"] == "Q4_0"
            and row["kv_type"] == "f16" and row["context_tokens"] == 32768
            and row["draft_max"] == 2):
        print(row["draft_file"], round(row["overhead_bytes"] / 2**20, 1), "MiB")
```

A zero draft limit gives the baseline, repeated for each draft file. `overhead_bytes` subtracts this baseline from `total_bytes`. These plans use one slot, four CPU threads, no repacking, Flash Attention, 512 batch tokens and 128 microbatch tokens. This differs from the default CLI table. Count embedded weights once. Add the separate draft weights if present, both context allocations and the larger of the two compute reservations. The target and draft share compute space. Check the model’s terms and allow additional memory for the runtime.

The [verification record](https://huggingface.co/datasets/paulccg/which-gguf/blob/main/verification/mtp-checks.json) identifies the full-file comparisons. [Reproduce the plans](https://github.com/paul-cch/which-gguf/tree/main/tools/mtp) with the two sizing archives under `geometry/`, or [test generation on your CPU](https://github.com/paul-cch/which-gguf/blob/main/tools/mtp/benchmark.md). A memory estimate cannot predict throughput or confirm output quality.

## Nemotron Labs Cascade 3 30B A3B

All 127 [pinned builds](https://github.com/paul-cch/which-gguf/blob/main/tools/cascade/sources.json) inserted one extra token, ID 1, before the first message in llama.cpp b13638. NVIDIA [fixed the upstream tokenizer](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/discussions/17#6b2c487841bdb9e44b5883d4). Adding `--override-kv tokenizer.ggml.add_bos_token=bool:false` at launch made every rendered prompt and token sequence match the corrected reference. Newer files may already have the fix.

Join the following tables on `first_sha256`, the publisher’s SHA-256 for the first GGUF file. [Check a file or compare two builds](https://paul-cch.github.io/which-gguf/cascade-3/) without downloading weights.

| Table | Rows | Each row |
| --- | ---: | --- |
| [cascade_files](https://huggingface.co/datasets/paulccg/which-gguf/viewer/cascade_files/train) | 127 | One build, its source, file size, expert layout, header hash and prompt totals. |
| [cascade_prompts](https://huggingface.co/datasets/paulccg/which-gguf/viewer/cascade_prompts/test) | 9,144 | One chat history, thinking setting and build before or after the override. Includes token counts, status and token-sequence hashes. |
| [cascade_plans](https://huggingface.co/datasets/paulccg/which-gguf/viewer/cascade_plans/train) | 11,430 | One CPU plan. Sum `weights`, `state` and `compute` for planned bytes. |
| [cascade_tensors](https://huggingface.co/datasets/paulccg/which-gguf/viewer/cascade_tensors/train) | 51,157 | One tensor, its type, dimensions, part, absolute byte offset within that part and storage size. |

The 36 cases per build yield 20 distinct reference token sequences. The test uses real tokenizer metadata and no inference. These results cannot establish answer quality or peak memory. See the [method, source and replay instructions](https://github.com/paul-cch/which-gguf/tree/main/tools/cascade).

## Mistral 5 Nano Preview

Seven GGUFs from [one Xylolabs revision](https://huggingface.co/Xylolabs/NemoChonk-Nano-95B-A7B-Preview-GGUF/tree/34620bd5bb17acf74fd73ffdcd99f38c95f44867) lacked a chat template. For those files, the fallback left out the tool definitions in all 224 requests in the tool-menu group. Adding the [template from llama.cpp b13638](https://github.com/ggml-org/llama.cpp/blob/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098/models/templates/mistralai-NemoChonk.jinja) restored every expected input ID. The other 24 files already matched. [Check your copy locally](https://huggingface.co/spaces/paulccg/mistral-5-nano-gguf-check).

| Table | Rows | Each row describes |
| --- | ---: | --- |
| [nemo_prompts](https://huggingface.co/datasets/paulccg/which-gguf/viewer/nemo_prompts/test) | 9,920 | A history and effort setting, by build, with the default or override template. |
| [nemo_plans](https://huggingface.co/datasets/paulccg/which-gguf/viewer/nemo_plans/train) | 4,200 | A text CPU plan from 2K to 1M context for a file, cache, draft and draft limit. |
| [nemo_vision](https://huggingface.co/datasets/paulccg/which-gguf/viewer/nemo_vision/train) | 42 | A projector and image limit. Zero keeps the default. |

Join prompts and text plans on `repo_id`, `revision` and `quant`. An empty `override_sha256` means the default run. `first_difference` counts from zero and is empty on an exact match. Each template condition used 40 synthetic histories and four effort settings. Default matched high, leaving 120 distinct expected token sequences. The test stops at model input and does not measure generated answers or tool execution.

The CPU loader failed on three Magnitude builds and a Magnitude BF16 projector. Those files have no memory plans. [Reproduce the measurements](https://github.com/paul-cch/which-gguf/tree/main/tools/nemo) or [read the original protocol](https://github.com/paul-cch/which-gguf/blob/0500ed1b1ce60913f18cb46864bab73941bd5e0b/tools/nemo/prompts.md).

## Image input

The [vision table](https://huggingface.co/datasets/paulccg/which-gguf/viewer/vision/train) has 782 rows, one per projector file and image-token setting. File identity includes the repository, revision, filename and SHA-256. There are 169 distinct digests. The same bytes can appear in more than one repository. A zero `image_max_override` keeps the default. An `image_max_tokens` value of −1 means the planner did not report a numerical limit for a fixed-size encoder. Some overrides exceed the recommended range. The calculator uses the 712 rows with `in_picker` set to true.

The [vision_plans table](https://huggingface.co/datasets/paulccg/which-gguf/viewer/vision_plans/train) pairs each text build with eligible projectors, image budgets, contexts and cache types. Its 234,984 rows combine measured buffer allocations. Each row describes a plan for one sequence and one image.

```python
from datasets import load_dataset

plans = load_dataset("paulccg/which-gguf", "vision_plans", revision="v1.4.0", split="train")
for row in plans:
    if (row["repo_id"] == "unsloth/Qwen4-35B-A3B-GGUF" and row["quant"] == "UD-Q3_K_XL"
            and row["context_tokens"] == 32768 and row["kv_type"] == "f16"
            and row["image_max_override"] == 0):
        print(row["projector_repo_id"], row["projector_filename"],
              round(row["total_bytes"] / 2**30, 2), "GiB")
```

| Column | Meaning |
|---|---|
| `weight_bytes`, `work_output_bytes` | Vision weights and additional encoder buffers, in the vision table. The two add up to that table’s `total_bytes`. Audio-capable files can include audio allocations. |
| `projector_bytes` | The same vision total in the combined table. It includes the working space needed at the selected image limit. |
| `text_batch_delta_bytes` | Change in context and compute allocations relative to the 128-token text microbatch. Some encoders require all the image tokens in one microbatch. |
| `vision_delta_bytes` | Extra memory relative to the original text-only plan. It equals the preceding two columns added together. |
| `total_bytes` in `vision_plans` | Text model, context and compute at the indicated batch settings, plus `projector_bytes`. This already includes the batch change. |
| `download_bytes` | Sum of all text shard sizes and the projector’s file size. |

The [reproduction guide](https://github.com/paul-cch/which-gguf/tree/main/tools/vision#reproduce-the-vision-memory-plans) explains the CPU calculations and checks on embedding width. The plans leave room for one text sequence. Images use tokens in that same context. Matching widths alone cannot establish output quality or compatibility with another runtime.

## Muse Glimmer 1.5 30B

At 256K tokens, using Q8_0 keys with Q4_0 values instead of F16 saves 1.98 GiB in the planned CPU cache. These [llama.cpp b13638 measurements](https://github.com/paul-cch/which-gguf/blob/main/tools/glimmer/memory.md) use Flash Attention, a sliding window, a batch of 512, a microbatch of 128 and one sequence.

1. [glimmer_plans](https://huggingface.co/datasets/paulccg/which-gguf/viewer/glimmer_plans/train) has 7,080 rows for 59 distinct text GGUFs, four K/V pairs, ten context lengths and three modes. `fit` is the default output allocation used by llama-fit-params. `server` uses one output position. `dflash2` adds Meta’s INT4 draft and a separate F16 draft cache. The `total` column counts the larger compute buffer once if `shared` is 1. `repacked` is part of `model`. Sizes are bytes. Read `file_sha256` in shard order, split on `|`.
2. [glimmer_vision](https://huggingface.co/datasets/paulccg/which-gguf/viewer/glimmer_vision/train) has 42 rows for six image files. `limit=0` requests the 1,024-token default. For one image, add this table’s `total` once to the text plan. Image tokens share the text window.
3. [glimmer_features](https://huggingface.co/datasets/paulccg/which-gguf/viewer/glimmer_features/test) compares Meta INT4, Compact and Wide with Unsloth BF16 on four images outside calibration. Each row gives the image token count, mean, fifth percentile and minimum cosine to BF16, and relative Frobenius error. See the [vision protocol](https://github.com/paul-cch/which-gguf/tree/main/tools/glimmer) for the sampling and calibration details.

4. [glimmer_chartqa](https://huggingface.co/datasets/paulccg/which-gguf/viewer/glimmer_chartqa/test) has six records for each of 100 questions on 99 charts. Each used Magnitude’s IQ3_XXS text GGUF and a 256-token image cap. Compact and Meta INT4 scored 54 exact matches each and gave different answers nine times. Relaxed scoring gave Compact 61 matches and INT4 59. This small sample cannot establish a ranking.

Use `row` to pair trials across `variant`. The six `matches_*` columns compare normalized answers with the named vision file. The `q8`, `q4` and `bf16` rows use Unsloth’s Q8_0, Q4_K_M and BF16 files. Meta INT4 has its own `int4` row. [Compare 15 pairs by group and scoring rule](https://github.com/paul-cch/which-gguf/blob/glimmer-v1.2/data/glimmer-pairs.csv). Scoring follows the [same rules as Qwen4](#qwen4-vision-checks), but the two studies used different inference settings and image budgets. No images, prompts, labels or answer text are included. [Protocol and independent score checks](https://github.com/paul-cch/which-gguf/tree/main/tools/glimmer#chartqa-results).

The memory plans describe CPU buffers. In the answer trials, `server_peak_kib` records the Linux server process’s peak resident size so far, including text weights. Take the maximum per variant. It does not measure a single image’s cost. The `seconds` column records elapsed time on the test machine.

## Qwen4 vision checks

The [qwen4_chartqa table](https://huggingface.co/datasets/paulccg/which-gguf/viewer/qwen4_chartqa/test) pairs 100 questions across three vision files. The text GGUF stays fixed. The original BF16 projector and the [padded Q8 file](https://huggingface.co/paulccg/Qwen4-35B-A3B-mmproj-GGUF) both scored 87/100 under relaxed scoring. The Q8 file gained one correct answer and lost another. The ggml-org Q8 scored 85/100. These 99 charts cover a small part of a single benchmark. Two answers cannot establish a ranking.

```python
from datasets import load_dataset

checks = load_dataset("paulccg/which-gguf", "qwen4_chartqa", split="test")
for key in ("bf16", "standard", "padded"):
    rows = [r for r in checks if r["variant"] == key]
    print(key, sum(r["relaxed"] for r in rows), sum(not r["matches_bf16"] for r in rows))
```

The pair key is `row`, the zero-based row in the [pinned ChartQA test file](https://huggingface.co/datasets/HuggingFaceM4/ChartQA/tree/b605b6e08b57faf4359aeb2fe6a3ca595f99b6c5). `group` records human or machine authorship. Several rows can share an `image_sha256`. The booleans `exact` and `matches_bf16` compare the output to the label and to BF16 respectively, ignoring case and surrounding whitespace. `relaxed` also accepts answers within 5% of a nonzero numeric label, parsing percentages as fractions. The table includes token counts and a flag for reaching the generation limit. It excludes questions, images and answers. [Protocol and reproduction](https://github.com/paul-cch/which-gguf/blob/main/tools/vision/chartqa.md) · [ChartQA by Masry and colleagues](https://aclanthology.org/2022.findings-acl.177/).

The [qwen4_features table](https://huggingface.co/datasets/paulccg/which-gguf/viewer/qwen4_features/test) compares five projector variants to the original BF16 encoder on 12 images. Each of the 60 rows describes one image and projector with digests, dimensions, file bytes and the number of image tokens. `mean_cosine`, `p05_cosine` and `min_cosine` summarize similarity at matching token positions. `relative_l2` divides the norm of the change by the original norm. `byte_identical` flags an exact match of the projected features. [Explore three image maps](https://paul-cch.github.io/which-gguf/qwen4-vision/).

## Inside a GGUF

[GGUF Diff](https://paul-cch.github.io/which-gguf/gguf-diff/) compares the storage type, shape and byte count of each tensor across two builds. The [tensor_layouts table](https://huggingface.co/datasets/paulccg/which-gguf/viewer/tensor_layouts/train) has 1,209,147 rows. Each row describes one tensor in one build. To see which formats a publisher used for the routed expert weights, try this example with the [6.28 MB Parquet file](https://huggingface.co/datasets/paulccg/which-gguf/resolve/main/data/tensor_layouts.parquet).

```python
from collections import Counter
import re
import pyarrow.parquet as pq

columns = ["tensor_name", "storage_type"]
filters = [
    ("repo_id", "=", "unsloth/DeepSeek-V4.1-Flash-1214-GGUF"),
    ("quant", "=", "UD-Q3_K_XL"),
]
rows = pq.read_table("tensor_layouts.parquet", columns=columns, filters=filters)
experts = re.compile(r"blk[.]\d+[.]ffn_(gate_up|gate|up|down)_exps[.]weight")
print(Counter(r["storage_type"] for r in rows.to_pylist() if experts.fullmatch(r["tensor_name"])))
```

Of 120 routed expert tensors, 91 use MXFP4, 8 use Q3_K and 21 use IQ formats. [Compare the Q4 build](https://paul-cch.github.io/which-gguf/gguf-diff/#a=unsloth%2FDeepSeek-V4.1-Flash-1214-GGUF%3AUD-Q3_K_XL&b=unsloth%2FDeepSeek-V4.1-Flash-1214-GGUF%3AUD-Q4_K_XL&group=experts) to see all 120 in MXFP4.

Within a build, `tensor_name` is unique. The `ne0` to `ne3` dimensions follow GGML order with ones for omitted dimensions. `part` starts at one. `file_offset` starts at zero in the named file. `tensor_bytes` includes block scales and excludes padding. If two builds share a file, its tensors occur in each build. Use `file_sha256` and `file_offset` to identify a stored tensor across builds. Equal types and shapes do not imply equal weights or similar output quality. [Reproduce the index](https://github.com/paul-cch/which-gguf/tree/main/tools/gguf_diff).

Two Qwen4-35B-A3B releases labelled Q8_0 differ by 10.23 GiB on disk. A single embedding table accounts for 9.54 GiB of that difference. [Compare eight builds from four publishers](https://paul-cch.github.io/which-gguf/qwen4-gguf-sizes/).

Use the [tensor table](https://huggingface.co/datasets/paulccg/which-gguf/resolve/main/data/tensor_types.parquet) to see how much space each type occupies. For example, 96.12% of the tensor bytes in this gpt-oss-120b Q8_0 build use MXFP4.

```python
from datasets import load_dataset

types = load_dataset("paulccg/which-gguf", "tensor_types", split="train")
for row in types:
    if row["repo_id"] == "unsloth/gpt-oss-120b-GGUF" and row["quant"] == "Q8_0":
        print(row["storage_type"], f'{row["tensor_bytes"] / row["all_tensor_bytes"]:.2%}')
```

The 10,770 rows cover 27 storage types across the 2,185 indexed builds. Each row combines all shards of one build for one `storage_type`. The columns `tensor_count`, `elements` and `tensor_bytes` describe that type. The columns `all_tensors`, `all_elements`, `all_tensor_bytes` and `file_bytes` repeat the build totals. Subtract the tensor total from the file size for header and padding bytes. These figures describe storage. The memory planner accounts for loading and repacking separately.

Join the two tables on `repo_id`, `revision` and `quant`. Select one context and cache before joining to avoid multiplying storage counts. Use `build_id` to identify duplicate sets of files across publishers. It is the SHA-256 of the ordered lowercase file digests joined by `|`. The [reader](https://github.com/paul-cch/which-gguf/blob/main/tools/tensors.py) verifies total elements and file lengths.

## Find four-bit files for a 16 GiB laptop

This query keeps 3 GiB free and asks for a 32K context. The default subset contains the text memory plans in the `train` split.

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

Use `revision="v1.0.0"` for the original plans or `revision="v1.2.0"` for both tables. The [compact JSON index](https://huggingface.co/datasets/paulccg/which-gguf/resolve/v1.0.0/catalog.json) supplies the browser app and CLI. The [offline MCP server](https://github.com/paul-cch/which-gguf#offline-mcp-server) includes both indexes and answers queries locally.

## Plan a build on another backend

[Open the device checker](https://huggingface.co/spaces/paulccg/llama-cpp-gguf-vram-calculator) to generate a command for your local `llama-fit-params`. It can compare GPU layer counts without fetching the weights. The 4.6 MiB [sizing archive](https://huggingface.co/datasets/paulccg/which-gguf/tree/v1.3.0/geometry) includes the tensor shapes, types and offsets needed by the planner. The 2,563 distinct GGUF files it describes total 39.39 TiB. The archive contains no model weights or original vocabulary.

Three companion files document the checks on those plans.

- [Template checks](https://huggingface.co/datasets/paulccg/which-gguf/blob/main/verification/template-checks.csv) record the matching plan count and template hashes for each build. The CPU planner reproduced all 46,032 original plans.
- [Device checks](https://huggingface.co/datasets/paulccg/which-gguf/blob/main/verification/device-checks.json) compare six complete GGUFs with their templates on two Linux CPU builds and a software Vulkan driver. All 36 pairs returned the same MiB rows. These checks cover planning only. No physical GPU was measured.
- [Host row checks](https://huggingface.co/datasets/paulccg/which-gguf/blob/main/verification/fit-print.csv) compare plain `llama-fit-params --fit-print on` output at 2K F16 with the full breakdown. The separate CPU_REPACK buffer held at least 1 GiB in 597 builds. The default table already includes that buffer in `model_bytes`.

[Reproduction instructions](https://github.com/paul-cch/which-gguf#device-check) include the planner version, backend settings and limits.

## What one row means

These are the columns in the default memory table.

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

Each default plan uses one text sequence, Flash Attention, 512 batch tokens and 128 microbatch tokens. Windows double from 2K to 256K and stop at the model’s declared limit. Unsupported combinations have no row. The default table excludes vision projectors, draft models and adapters.

## How long does one expert projection take?

The [expert_timings table](https://huggingface.co/datasets/paulccg/which-gguf/viewer/expert_timings/test) contains 20,736 calls to ggml’s MUL_MAT_ID with synthetic DeepSeek V4.1 Flash 1214 shapes. On one AVX2 thread, six active expert matrices in IQ3_S and Q3_K both occupied 30.41 MB. The median paired CPU time ratios ranged from 2.39 to 3.12 across two runs and two shapes. [Compare all nine formats](https://paul-cch.github.io/which-gguf/expert-cpu/) or [run the test yourself](https://github.com/paul-cch/which-gguf/blob/main/tools/gguf_diff/expert-cpu.md).

Each row records one call. Group by `run`, `shape`, `round` and `storage_type`, average the 16 repetitions, then divide by the reference format’s mean for the same run, shape and round. Take the median of those ratios across the 36 rounds. The `cpu_ns` and `wall_ns` columns measure process and elapsed time in nanoseconds. The first run kept 64 zero CPU readings in Q2_K. The second had none. Both runs used one shared VM with different background loads. The results describe this operator and cannot predict whole-model throughput.

## What the estimates can tell you

In [six checks with full weights](https://github.com/paul-cch/which-gguf/blob/main/data/runtime-checks.json), the three planned buffer sizes matched the loaded buffers byte for byte. Those checks cover small CPU models. The separate CLI runs reached peak resident memory from 33 MiB below to 473 MiB above the planned totals. Keep room for the runtime, operating system and other applications.

The default table estimates CPU allocations. See `apple_metal` for the separate Apple M3 plans. GPU offloading, CUDA, runtime versions and paging can all change what fits. This table measures neither speed nor output quality.

## Reuse

Original numerical results and the compiled index are [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The [code](https://github.com/paul-cch/which-gguf) is MIT licensed. Each model retains its own terms. No weights or original tokenizer data are distributed here.
