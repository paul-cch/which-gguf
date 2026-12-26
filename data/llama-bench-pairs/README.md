---
pretty_name: "llama-bench speed comparisons for local LLMs"
license: cc-by-4.0
size_categories:
  - 1K<n<10K
tags:
  - llama-bench
  - llama-cpp
  - gguf
  - inference
  - benchmarks
  - gpu-offload
  - kv-cache
  - context-length
  - apple-silicon
  - metal
  - cuda
  - quantization
  - mixture-of-experts
  - local-llm
configs:
  - config_name: pairs
    default: true
    data_files:
      - split: train
        path: pairs.parquet
  - config_name: measurements
    data_files:
      - split: train
        path: measurements.parquet
  - config_name: sources
    data_files:
      - split: train
        path: sources.parquet
---
# How much speed do you give up to save memory?

On an RTX 5090, Qwen4-35B-A3B generated **197.37 tokens/s** with no CPU expert offload requested. Asking the CPU to handle experts from the first 12 layers brought that down to **106.57 tokens/s**. The highest total GPU memory reading fell by **5,428 MiB**. [Khadim Hussain](https://khadim.tech/llm-benchmarks) ran those tests with UD-Q4_K_M weights and 4,096 tokens in the cache.

[Compare those two runs](https://paul-cch.github.io/which-gguf/llama-bench/results/#k199.k200) · [Pick another GPU](https://paul-cch.github.io/which-gguf/llama-bench/results/) · [See the M5 Ultra results](https://paul-cch.github.io/which-gguf/llama-bench/results/#matrix) · [Download all three tables as CSV](https://github.com/paul-cch/which-gguf/releases/tag/llama-bench-pairs-v1.0.0)

There are **1,661 comparisons** from six public datasets, covering 35 model labels and 18 hardware labels. Each pair changes one recorded setting on the same reported hardware. Use these pairs to choose a setting to test on your own machine.

| What changed? | Pairs | Example |
| --- | ---: | --- |
| Context depth | 972 | [Nanbeige4.3 3B on M5 Pro, 512 to 32,768 tokens](https://paul-cch.github.io/which-gguf/llama-bench/results/#n4001.n4003) |
| Model file | 413 | [Qwen3.5 4B on RTX 3060, Q4_K_M to Q8_0](https://paul-cch.github.io/which-gguf/llama-bench/results/#a018.a021) |
| Layers with experts on the CPU | 172 | [Qwen4 on RTX 5090, 0 to 12 layers](https://paul-cch.github.io/which-gguf/llama-bench/results/#k199.k200) |
| Requested GPU layers | 52 | [Llama 3.1 8B on RTX 4050 Laptop, 24 to 99](https://paul-cch.github.io/which-gguf/llama-bench/results/#k032.k034) |
| KV cache type | 52 | [Qwen3.8 27B on RTX 5090, Q8_0 to Q4_0 at 64K](https://paul-cch.github.io/which-gguf/llama-bench/results/#k152.k151) |

## Use the tables

```python
from datasets import load_dataset

pairs = load_dataset("paulccg/llama-bench-pairs", "pairs", split="train")
example = next(row for row in pairs if row["pair_id"] == "k199.k200")
print(example["a_tps"], example["b_tps"], example["view_url"])
```

1. [Pairs](https://huggingface.co/datasets/paulccg/llama-bench-pairs/viewer/pairs/train) has one row per unordered pair. `change` names the field, `a_setting` and `b_setting` give its values, and `change_percent` is `100 × (b_tps / a_tps − 1)`. The changed field is null among the shared settings. The A/B order follows numeric values, F16 then Q8_0 then Q4_0, or alphabetical file labels. It does not indicate a recommendation.
2. [Measurements](https://huggingface.co/datasets/paulccg/llama-bench-pairs/viewer/measurements/train) has 947 rows. Join both `a_id` and `b_id` to `run_id`. Each speed is the mean of three generation rates in tokens per second. `sd` is their sample standard deviation. `depth` counts tokens already in the KV cache. `generation` is 128 or 256 new tokens. `params_b` is the reported parameter count in billions.
3. [Sources](https://huggingface.co/datasets/paulccg/llama-bench-pairs/viewer/sources/train) lists the six authorship records and pinned revisions. Join on `source`. Each measurement has an `input_file` and a one-based `record`, excluding CSV headers. `raw_file` points to original timings where available. [Source files and SHA-256 digests](https://huggingface.co/datasets/paulccg/llama-bench-pairs/blob/main/sources.json) cover 111 inputs including the six dataset cards.

The Hub calls the split `train`. These are measurements. No weights, prompts or generated text are included.

## What the numbers mean

We held the source, date, reported machine, backend, build, model, parameter count and other recorded controls fixed. We also matched repository and revision where available. **54 possible Qwen3.8 comparisons were excluded** because one file had 26.9B reported parameters and the other had 27.32B. Even two files with the same count can differ in more than bit width.

We read CPU expert counts from the notes of 117 Local LLM Advisor records. These runs requested 99 GPU layers while keeping some experts in system RAM. For 114 Apple silicon runs we calculated the arithmetic mean and sample SD of the three rates from the raw generation times. The other 833 rows use the authors’ summary statistics. [Rebuild the tables or check the matching code](https://github.com/paul-cch/which-gguf/tree/llama-bench-pairs-v1.0.0/tools/llama_bench/pairs).

- **Speed** excludes reading the prompt, tokenization and sampling. Nine runs have an SD above 10% of the mean. `high_spread` marks those runs and all 30 affected pairs.
- **Memory** is available for some of Khadim Hussain’s tests. `peak_vram_mib` is the highest total device use sampled by `nvidia-smi` every 0.4 seconds over a whole setting. It can include multiple depths and desktop activity. The viewer omits the memory comparison when changing depth.
- **Missing details** remain unknown. In 824 rows `kv` is `Unreported`. A match between two unknowns does not establish that the actual settings were the same. A `gpu_layers` value of −1 means automatic placement.
- **Dependence** matters. Four rows have no match. The remaining 943 can each appear in more than one pair. These comparisons cannot establish hardware rankings, answer quality or throughput on another system.

## Credit and reuse

| Original measurements | Author | Rows used |
| --- | --- | ---: |
| [llama-bench results on consumer GPUs and laptops](https://huggingface.co/datasets/khadim-hussain/llama-bench-consumer-gpus/tree/2d8973a712df9f9f06fdddeb2041dde94e581c8a) | [Khadim Hussain](https://khadim.tech/llm-benchmarks) | 199 |
| [Measured llama.cpp benchmarks](https://huggingface.co/datasets/LocalLLMAdvisor/local-llm-advisor-benchmarks/tree/5344bd2819acb1fccb43814895a54f14c4e61955) | [Local LLM Advisor](https://localllmadvisor.com) | 634 |
| [M5 Ultra LLM speed](https://huggingface.co/datasets/tristanbes/m5-ultra-llm-bench/tree/cb78e33292442f8f6f430dd3a3b9acdef4fe9707) | [tristanbes](https://huggingface.co/tristanbes) | 96 |
| [Nanbeige4.3-3B on a 64GB M5 Pro Mac mini](https://huggingface.co/datasets/pratikgx/nanbeige4.3-3b-m5-pro-mac-mini-bench/tree/cebbfa6c45aa09930e679f21203bee96cf243bac) | [Pratik Gandhi](https://huggingface.co/pratikgx) | 6 |
| [LFM3-1.7B on Apple M5 Pro Mac mini](https://huggingface.co/datasets/pratikgx/lfm3-1.7b-m5-pro-mac-mini-bench/tree/c3bcfcac1a98ff507f1a666d3681c528cb4ec4c7) | [Pratik Gandhi](https://huggingface.co/pratikgx) | 4 |
| [Qwen3.8-27B pi-adapted on a 64GB M5 Pro Mac mini](https://huggingface.co/datasets/pratikgx/qwen3.8-27b-pi-adapted-m5-pro-mac-mini-bench/tree/fa107f039ff3ed62bbcc06e2db1ec5cdeab23f9f) | [Pratik Gandhi](https://huggingface.co/pratikgx) | 8 |

The [Which GGUF? project](https://github.com/paul-cch/which-gguf) selected the measurements, normalized names and units, extracted settings from notes, checked the timing summaries and matched the pairs. The authors ran the original tests independently. Please credit the authors of the rows you use, link to their pinned sources and the [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/), and describe any further changes. The data in this release are separate from the [CC0 memory plans](https://huggingface.co/datasets/paulccg/which-gguf).
