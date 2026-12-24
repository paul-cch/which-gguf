---
title: DeepSeek V4.1 Flash 1214 · GGUF and Engram calculator
emoji: 🧮
colorFrom: green
colorTo: blue
sdk: static
app_file: index.html
license: mit
short_description: Choose a table, check CPU RAM and get the llama.cpp command
thumbnail: https://huggingface.co/spaces/paulccg/deepseek-v4-1-flash-gguf/resolve/main/cover.png
tags:
  - deepseek
  - deepseek-v4
  - gguf
  - llama-cpp
  - engram
  - quantization
  - local-llm
  - offline
datasets:
  - paulccg/which-gguf
models:
  - deepseek-ai/DeepSeek-V4.1-Flash-1214
  - unsloth/DeepSeek-V4.1-Flash-1214-GGUF
  - paulccg/DeepSeek-V4.1-Flash-1214-Engram-PTQ1_0-GGUF
---

# Do I need all 507 GB of DeepSeek Q4?

Unsloth’s `UD-Q4_K_XL` download includes a **208.90 GB Q8_0 lookup table**. Keep the other eight files and choose the IQ4_NL table instead. The download falls from 506.85 to 408.54 GB. That saves **98.31 GB** by reducing the precision of the table. The main weights stay the same.

[Try the Q4 example](https://paul-cch.github.io/which-gguf/deepseek-v4-1-flash/) · [Save the offline calculator](https://huggingface.co/spaces/paulccg/deepseek-v4-1-flash-gguf/resolve/main/index.html?download=true) · [Download all 1,584 plans](https://huggingface.co/spaces/paulccg/deepseek-v4-1-flash-gguf/resolve/main/deepseek-1214.csv?download=true)

**What if I have less space?** [Try the experimental PTQ1_0 table](https://paul-cch.github.io/which-gguf/deepseek-v4-1-flash/#build=UD-Q4_K_XL&table=PTQ1_0&ctx=32768&kv=f16&have=0). It brings the same Q4 build down to **340.96 GB**. Skip part 8 and keep part 9. If you have the main weights already, the extra download is 43.01 GB. We checked CPU lookups and [measured the loss of precision](https://huggingface.co/paulccg/DeepSeek-V4.1-Flash-1214-Engram-PTQ1_0-GGUF#how-much-information-changes). We don’t yet know how it affects answers.

Enter the free GiB on your drive and how much you want to keep free. The calculator shows the tables that fit and counts only the files you still need. Include space for temporary files in your reserve. Neither disk value appears in a shared link.

## Which file can I skip?

Select your build, table, context length and cache format. The app shows the part to skip and gives you the Hugging Face CLI and llama.cpp commands. If you have the complete build, tick the box to download just the replacement. Keep the old table if you want to compare outputs. You can save the SHA-256 list and verify the files locally.

| Unsloth build | Bundled table | Table position |
|---|---|---|
| UD-IQ1_S, UD-IQ1_M | IQ4_NL | 5 of 5 |
| UD-IQ2_XXS | Q5_K | 6 of 6 |
| UD-Q2_K_XL | Q5_K | 7 of 7 |
| UD-IQ3_XXS | Q6_K | 7 of 7 |
| UD-IQ3_S | Q6_K | 8 of 8 |
| UD-Q3_K_XL | Q8_0 | 8 of 8 |
| UD-Q4_K_XL, Q8_0 | Q8_0 | 8 of 9 |
| UD-Q8_K_XL | MXFP8 | 8 of 9 |
| BF16 | BF16 | 8 of 9 |

**Already have UD-Q8_K_XL?** Stock llama.cpp can’t read the original MXFP8 table correctly. [Get a command to use Q8_0 instead](https://paul-cch.github.io/which-gguf/deepseek-v4-1-flash/#build=UD-Q8_K_XL&table=Q8_0&ctx=32768&kv=f16&have=1). If you have Q8_0, you already have the same main weights. [Compare the checksums](https://paul-cch.github.io/which-gguf/identify/#reuse?repo=unsloth%2FDeepSeek-V4.1-Flash-1214-GGUF%40d84dcdef7b153330554f89c54070152486b12b8f&have=Q8_0%2FDeepSeek-V4.1-Flash-1214-Q8_0-00001-of-00009.gguf&want=UD-Q8_K_XL%2FDeepSeek-V4.1-Flash-1214-UD-Q8_K_XL-00001-of-00009.gguf) or read [Unsloth’s compatibility note](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/blob/d84dcdef7b153330554f89c54070152486b12b8f/engram/README.md#mxfp8-note).

## Why does Q8 cache take more RAM here?

At [1,048,576 tokens](https://paul-cch.github.io/which-gguf/deepseek-v4-1-flash/#build=UD-Q4_K_XL&table=IQ4_NL&ctx=1048576&kv=q8_0&have=0), the context allocation drops by about 1,464 MiB when you change from F16 to Q8_0. The compute buffer grows by about 2,048 MiB. The server plan adds **583 MiB** overall. The same direction held at all eight tested context lengths. The 66 weight and table combinations shared one context and compute profile.

We used llama.cpp b13638 with one CPU chat slot, four threads, batch 512, microbatch 128, Flash Attention on and repacking off. Each estimate counts the entire lookup table. The OS can load pages on demand. Leave room for the rest of the system.

The app runs locally. It contains no model weights and makes no requests when you change a plan. The measurements use real GGUF headers and sparse files, with the original table physically absent during replacement checks. They cannot establish peak RAM, speed or answer quality.

[Source and reproduction](https://github.com/paul-cch/which-gguf/blob/main/tools/deepseek/replay.md) · [Pinned files](https://github.com/paul-cch/which-gguf/blob/main/tools/deepseek/manifest.json) · [Plan another model](https://huggingface.co/spaces/paulccg/which-gguf) · [Checksums](https://huggingface.co/spaces/paulccg/deepseek-v4-1-flash-gguf/blob/main/SHA256SUMS)
