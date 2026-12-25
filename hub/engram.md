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

# Qwen4-35B-A3B in 15.23 GiB on disk

**Save 6.56 GiB by changing the second file.** The first is a byte-for-byte copy of Unsloth’s UD-IQ2_XXS. The second holds a 4.17 GiB lookup table. Both load together in stock llama.cpp.

A short chat peaked at **11.45 GiB of RAM** on a Linux CPU. Shrinking the table cost 27 correct first choices in a sample of 4,096 predictions. If you have Unsloth’s first file already, you can [reuse it and download just the table](https://paul-cch.github.io/which-gguf/qwen4-engram/#first=iq2&table=PTQ1_0&reuse=1).

[**Pick your files and copy a command**](https://paul-cch.github.io/which-gguf/qwen4-engram/) · [IQ2 scores](./iq2-predictions.csv) · [Q3 scores](./predictions.csv) · [Checksums](./SHA256SUMS)

![UD-IQ2_XXS with the original and smaller table. Total size drops from 21.79 to 15.23 GiB. Perplexity rises from 7.037 to 7.200 on this sample.](./engram.png)

## Run the smallest pair

With [llama.cpp b13638](https://github.com/ggml-org/llama.cpp/releases/tag/b13638), use the quant tag to pick both files from the Hub.

```sh
llama-cli -hf paulccg/Qwen4-35B-A3B-Engram-GGUF:UD-IQ2_XXS \
  --lazy-mode auto --no-repack --fit off -ngl 0 -fa on -c 2048 -t 4 -tb 4 -b 512 -ub 128
```

To pin the exact tested pair, start in an empty folder with the [hf CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) and llama.cpp on your PATH. Keep both files together and open the first.

```sh
hf download paulccg/Qwen4-35B-A3B-Engram-GGUF --revision v1.1 \
  --include 'UD-IQ2_XXS/*.gguf' --local-dir .
llama-cli -m UD-IQ2_XXS/Qwen4-35B-A3B-Engram-UD-IQ2_XXS-00001-of-00002.gguf \
  --offline --lazy-mode auto --no-repack --fit off -ngl 0 -fa on -c 2048 -t 4 -tb 4 -b 512 -ub 128
```

The inference tests used local files. We also checked that the offline Hub selector in `llama-fit-params` resolves each tag to the same memory plan as its local pair, using the GGUF headers.

## Which files should I download?

Choose one row. The first file contains the transformer weights. Q2_0 and PTQ1_0 describe only the lookup table in the second file.

| First file | Table | Second file | Total on disk | How to load it |
| --- | --- | ---: | ---: | --- |
| [UD-IQ2_XXS](./tree/main/UD-IQ2_XXS) | PTQ1_0 | 4.17 GiB | **15.23 GiB** | Open the first of two numbered files |
| [UD-Q3_K_XL](./tree/main/UD-Q3_K_XL) | Q2_0 | 5.36 GiB | 23.40 GiB | Open the first of two numbered files |
| [UD-Q3_K_XL](./tree/main/UD-Q3_K_XL) | [PTQ1_0](./tree/main/engram) | 4.17 GiB | 22.20 GiB | Give llama.cpp the first file and `--ple` |

The original Unsloth pairs have a 10.73 GiB IQ4_NL table. They total [21.79 GiB for IQ2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ2_XXS) and [28.76 GiB for Q3](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q3_K_XL). Our two PTQ1_0 packages have identical table data. Three bytes in the header identify the numbered version as the second shard of a pair.

### Q3 with the half-size Q2_0 table

```sh
hf download paulccg/Qwen4-35B-A3B-Engram-GGUF --revision v1.1 \
  --include 'UD-Q3_K_XL/*.gguf' --local-dir .
llama-cli -m UD-Q3_K_XL/Qwen4-35B-A3B-Engram-UD-Q3_K_XL-00001-of-00002.gguf \
  --offline --lazy-mode auto --no-repack --fit off -ngl 0 -fa on -c 2048 -t 4 -tb 4 -b 512 -ub 128
```

### Q3 with the smallest table

```sh
hf download paulccg/Qwen4-35B-A3B-Engram-GGUF --revision v1.1 --local-dir . \
  UD-Q3_K_XL/Qwen4-35B-A3B-Engram-UD-Q3_K_XL-00001-of-00002.gguf \
  engram/Qwen4-35B-A3B-Engram-PTQ1_0.gguf_file
llama-cli -m UD-Q3_K_XL/Qwen4-35B-A3B-Engram-UD-Q3_K_XL-00001-of-00002.gguf \
  --ple engram/Qwen4-35B-A3B-Engram-PTQ1_0.gguf_file \
  --offline --lazy-mode auto --no-repack --fit off -ngl 0 -fa on -c 2048 -t 4 -tb 4 -b 512 -ub 128
```

If you have the exact Unsloth UD-Q3_K_XL first shard, [choose the reuse option](https://paul-cch.github.io/which-gguf/qwen4-engram/#first=q3&table=PTQ1_0&reuse=1). The command checks both [SHA-256 values](./SHA256SUMS). We also ran this layout with only shard one in its folder and the PTQ1_0 file supplied separately.

## What does the smaller download cost?

We used 16 passages from the [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext) raw test split. Each model saw the same 512 tokens per passage. We scored the last 256 against the actual next tokens. Each comparison holds the first file fixed and uses its own original IQ4_NL table as the reference.

| First file | Table | Perplexity ↓ | Correct first choices | Changed vs original | Mean KL in nats ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| IQ2 | IQ4_NL | 7.037 | 2,320 / 4,096 | 0 | 0 |
| IQ2 | PTQ1_0 | 7.200 | 2,293 / 4,096 | 378 | 0.0594 |
| Q3 | IQ4_NL | 7.268 | 2,303 / 4,096 | 0 | 0 |
| Q3 | Q2_0 | 7.402 | 2,314 / 4,096 | 398 | 0.0677 |
| Q3 | PTQ1_0 | 7.426 | 2,293 / 4,096 | 445 | 0.0799 |

The same table swap cost 27 correct choices with IQ2 and 10 with Q3. Perplexity rose 2.31% and 2.17% respectively. The IQ2 reference happened to score better than the Q3 reference on these passages. This small English sample gives little basis for ranking the two first files or predicting performance on chat, coding or long prompts.

- IQ2 [protocol](https://github.com/paul-cch/which-gguf/tree/c4aa20b5a0daec7962f299bf6e5a5e5b92794efb/tools/engram#smaller-first-file-separate-comparison) · [32 measurements](./iq2-predictions.csv) · [summary](./iq2.json)
- Q3 [protocol](https://github.com/paul-cch/which-gguf/tree/303907aa21f58e7b41922a15d603fa92072d8960/tools/engram) · [48 measurements](./predictions.csv) · [summary](./results.json)

### What changed on WinoGrande?

With the same UD-IQ2_XXS first file and F16 cache, PTQ1_0 got **910 of 1,267** questions right and IQ4_NL got **905**. The table swap [changed 127 answers](https://paul-cch.github.io/which-gguf/qwen4-ple/answers/#from=iq4&to=ptq). PTQ1_0 gained 66 and lost 61. This test asks the model to choose between two sentence completions. WikiText measures next-token predictions.

Across six groups on a Linux CPU, peak process memory reached 14.51 GiB for PTQ1_0 and 14.32 GiB for IQ4_NL. Both tables loaded on demand. Which pages stay in RAM depends on the prompts. [See the six runs and reproduce the test](https://github.com/paul-cch/which-gguf/blob/main/tools/engram/answers.md).

## Memory and compatibility

**[Compare four lookup tables](https://paul-cch.github.io/which-gguf/qwen4-ple/#device=MTL0&ctx=16384&kv=q8_0&mode=auto&table=PTQ1_0)** on the same UD-IQ2_XXS first file. At 16K with Q8 cache, the Apple M3 estimate went from 21.74 GiB with Unsloth’s IQ4_NL to 15.18 GiB with PTQ1_0. The saving came from the host allocation. Both use the Mac’s unified memory. The [13.5 KiB offline planner](https://github.com/paul-cch/which-gguf/releases/tag/qwen4-ple-fit-v1.0.0) checks your own llama.cpp build without weights.

With lazy loading, llama.cpp reads rows as it needs them. In one short 2K-context chat check per layout, peak process memory was 11.45 GiB for IQ2 with PTQ1_0, 18.42 GiB for Q3 with Q2_0 and 18.45 GiB for Q3 with PTQ1_0. All three answered the arithmetic check correctly.

**Will it fit in 16 GiB?** The IQ2 pair ran on a 24 GiB machine. The 2K F16 allocation estimate was 15.01 GiB. Longer prompts can bring more rows into memory, and the OS and other apps also need space. We haven’t tested a 16 GiB device.

We tested Linux x86-64 CPU inference on llama.cpp b13638 with four threads and an F16 cache. The [18 IQ2 plans](./iq2-plans.csv) and [36 Q3 plans](./plans.csv) cover 2K–256K context and F16, Q8_0 and Q4_0 caches. GPU estimates cover allocation only. We haven’t tested GPU inference, other inference engines, vision or long-context quality with these files.

## How we made it

The [Qwen team](https://huggingface.co/Qwen/Qwen4-35B-A3B) released Qwen4-35B-A3B. [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) separated the table from the other weights. We copied both first files unchanged and started from Unsloth’s BF16 table for both new encodings. Each of its 160,003,584 rows has 128 values. We fitted scales to minimize squared reconstruction error before rounding to FP16, then used standard llama.cpp formats.

Every block was decoded during conversion. An independent decoder checked 39,064 sampled rows. [Verification results](./verification.json) · [IQ2 packaging](./iq2-package.json) · [Rebuild the files](https://github.com/paul-cch/which-gguf/tree/main/tools/engram) · [NOTICE](./NOTICE) · [Apache 2.0](./LICENSE)

This independent conversion is part of [Which GGUF?](https://huggingface.co/spaces/paulccg/which-gguf). See also the [469 MiB Qwen4 vision projector](https://huggingface.co/paulccg/Qwen4-35B-A3B-mmproj-GGUF) and the [comparison of eight Qwen4 downloads](https://paul-cch.github.io/which-gguf/qwen4-gguf-sizes/).
