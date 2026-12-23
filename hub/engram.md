---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
inference: false
tags:
- gguf
- llama-cpp
- qwen4
- qwen4_moe
- engram
- ngram
- quantization
- cpu
- ternary
---

# Qwen4-35B-A3B GGUF with a smaller n-gram table

**Download 22.20 GiB instead of 28.76 GiB** for the same UD-Q3_K_XL first file with a smaller lookup table. Already have [Unsloth’s first shard](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q3_K_XL)? You can download just the 4.17 GiB table.

[**Choose your files and get a command**](https://paul-cch.github.io/which-gguf/qwen4-engram/) · [All 48 measurements](./predictions.csv) · [Conversion and scoring code](https://github.com/paul-cch/which-gguf/tree/main/tools/engram)

![The first file stays the same. Reducing the second from 10.73 to 4.17 GiB raised perplexity from 7.268 to 7.426 on this sample.](./engram.png)

## Which files should I download?

| Table | Second file | Total on disk | How to load it |
| --- | ---: | ---: | --- |
| [Q2_0](./tree/main/UD-Q3_K_XL) | 5.36 GiB | 23.40 GiB | Open the first of two numbered files |
| [PTQ1_0](./tree/main/engram) | 4.17 GiB | 22.20 GiB | Give llama.cpp the first file and `--ple` |
| [Unsloth IQ4_NL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q3_K_XL) | 10.73 GiB | 28.76 GiB | Original pair for comparison |

**Choose one row.** The two smaller tables are alternatives. Q2_0 and PTQ1_0 describe the lookup table alone. The transformer weights in the first file are identical across all three rows.

### Simplest setup with Q2_0

Use the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) and [llama.cpp b13638](https://github.com/ggml-org/llama.cpp/releases/tag/b13638). These Linux CPU examples assume both tools are on your PATH.

```sh
hf download paulccg/Qwen4-35B-A3B-Engram-GGUF --revision v1.0 \
  --include 'UD-Q3_K_XL/*.gguf' --local-dir .
llama-cli -m UD-Q3_K_XL/Qwen4-35B-A3B-Engram-UD-Q3_K_XL-00001-of-00002.gguf \
  --offline --lazy-mode auto --no-repack --fit off -ngl 0 -fa on -c 2048 -t 4 -tb 4 -b 512 -ub 128
```

### Smallest download with PTQ1_0

```sh
hf download paulccg/Qwen4-35B-A3B-Engram-GGUF --revision v1.0 --local-dir . \
  UD-Q3_K_XL/Qwen4-35B-A3B-Engram-UD-Q3_K_XL-00001-of-00002.gguf \
  engram/Qwen4-35B-A3B-Engram-PTQ1_0.gguf_file
llama-cli -m UD-Q3_K_XL/Qwen4-35B-A3B-Engram-UD-Q3_K_XL-00001-of-00002.gguf \
  --ple engram/Qwen4-35B-A3B-Engram-PTQ1_0.gguf_file \
  --offline --lazy-mode auto --no-repack --fit off -ngl 0 -fa on -c 2048 -t 4 -tb 4 -b 512 -ub 128
```

If you have the exact Unsloth UD-Q3_K_XL first shard, [select “I already have Unsloth’s first file”](https://paul-cch.github.io/which-gguf/qwen4-engram/#table=PTQ1_0&reuse=1). The command checks both [SHA-256 values](./SHA256SUMS). We also ran this layout with only shard one in its folder and the PTQ1_0 file supplied separately.

## What does the smaller download cost?

We used 16 passages from the [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext) raw test split. Each model saw the same 512 tokens per passage. We scored the last 256 against the actual next tokens.

| Table | Perplexity ↓ | Correct first choices | Changed vs original | Mean KL in nats ↓ |
| --- | ---: | ---: | ---: | ---: |
| IQ4_NL | 7.268 | 2,303 / 4,096 | 0 | 0 |
| Q2_0 | 7.402 | 2,314 / 4,096 | 398 | 0.0677 |
| PTQ1_0 | 7.426 | 2,293 / 4,096 | 445 | 0.0799 |

Q2_0 got 11 more top choices right, yet gave the true next tokens less probability overall. Both smaller tables raised prediction loss on 12 of 16 passages. A changed choice can be correct. These short English samples say little about coding, chat, reasoning or long prompts.

[Protocol fixed before inference](https://github.com/paul-cch/which-gguf/tree/303907aa21f58e7b41922a15d603fa92072d8960/tools/engram) · [Per-window scores](./predictions.csv) · [Summary](./results.json)

## Memory and compatibility

The disk savings do not translate directly into free RAM. With automatic lazy loading, llama.cpp reads rows as it needs them. In one short 2K-context chat check per layout, peak process memory was 18.42 GiB for Q2_0 and 18.45 GiB for PTQ1_0. Both answered the arithmetic check correctly. Larger inputs and other processes can increase memory needs.

We tested Linux x86-64 CPU inference on llama.cpp b13638 with four threads and an F16 cache. [36 allocation estimates](./plans.csv) cover 2K–256K context and F16, Q8_0 and Q4_0 caches. We have not verified GPU use, other inference engines, vision or long-context quality with these files.

## How we made it

The [Qwen team](https://huggingface.co/Qwen/Qwen4-35B-A3B) released Qwen4-35B-A3B. [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) separated the table from the other weights. We copied the first file unchanged and started from Unsloth’s BF16 table for both new encodings. Each of its 160,003,584 rows has 128 values. We fitted scales to minimize squared reconstruction error before rounding to FP16, then used standard llama.cpp formats.

Every block was decoded during conversion. An independent decoder checked 39,064 sampled rows. [Verification results](./verification.json) · [Rebuild the files](https://github.com/paul-cch/which-gguf/tree/main/tools/engram) · [NOTICE](./NOTICE) · [Apache 2.0](./LICENSE)

This independent conversion is part of [Which GGUF?](https://huggingface.co/spaces/paulccg/which-gguf). See also the [469 MiB Qwen4 vision projector](https://huggingface.co/paulccg/Qwen4-35B-A3B-mmproj-GGUF) and the [comparison of eight Qwen4 downloads](https://paul-cch.github.io/which-gguf/qwen4-gguf-sizes/).
