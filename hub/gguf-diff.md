---
title: GGUF Diff
emoji: 🔍
colorFrom: green
colorTo: blue
sdk: static
app_file: index.html
license: mit
short_description: Compare two GGUFs by tensor, layer and storage format
thumbnail: https://huggingface.co/spaces/paulccg/gguf-diff/resolve/main/preview.png
tags:
  - gguf
  - quantization
  - mixed-precision
  - llama-cpp
  - local-llm
  - webassembly
datasets:
  - paulccg/which-gguf
models:
  - unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF
  - unsloth/DeepSeek-V4.1-Flash-1214-GGUF
  - unsloth/Muse-Glimmer-1.5-30B-GGUF
  - unsloth/Qwen4-35B-A3B-GGUF
---

# GGUF Diff

What are you getting for that extra 4.64 GB? In Unsloth’s [NemoChonk Nano](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/tree/230bd63684ec5070de38c6feecec8ce2767de429), the Q4 and Q8 builds both store 90.19 billion routed expert weights in MXFP4. The whole increase comes from 394 other tensors moving from Q8_0 to BF16.

![NemoChonk Nano’s UD-Q4_K_XL and UD-Q8_K_XL builds have the same 47.92 GB of MXFP4 tensors.](https://huggingface.co/spaces/paulccg/gguf-diff/resolve/main/preview.png)

## Try a comparison

1. [Count the routed expert formats in DeepSeek V4.1 Flash 1214](https://paul-cch.github.io/which-gguf/gguf-diff/#a=unsloth%2FDeepSeek-V4.1-Flash-1214-GGUF%3AUD-Q3_K_XL&b=unsloth%2FDeepSeek-V4.1-Flash-1214-GGUF%3AUD-Q4_K_XL&group=experts). The Q3 build has eight Q3_K matrices out of 120. The Q4 build stores all 120 in MXFP4.
2. [Compare two Muse Glimmer files just 7.51 MB apart](https://paul-cch.github.io/which-gguf/gguf-diff/#a=unsloth%2FMuse-Glimmer-1.5-30B-GGUF%3AUD-IQ4_XS&b=unsloth%2FMuse-Glimmer-1.5-30B-GGUF%3AUD-Q4_K_XL). Some tensors grow and others shrink. Select a band to see which layers changed.
3. [Find the Qwen4 lookup table](https://paul-cch.github.io/which-gguf/gguf-diff/#a=unsloth%2FQwen4-35B-A3B-GGUF%3AUD-Q4_K_XL&b=unsloth%2FQwen4-35B-A3B-GGUF%3AUD-Q5_K_XL&group=lookup). One tensor accounts for 3.84 GB of the 6.96 GB increase. Open its row to see the shape, shard number and offset.

## How much of the second download do you already have?

Switching from [DeepSeek UD-IQ1_S to UD-IQ1_M](https://paul-cch.github.io/which-gguf/gguf-diff/#a=unsloth%2FDeepSeek-V4.1-Flash-1214-GGUF%3AUD-IQ1_S&b=unsloth%2FDeepSeek-V4.1-Flash-1214-GGUF%3AUD-IQ1_M) adds 17.42 GB to the total model size. Open **Already have A?** to see why you may still need 139.81 GB of new files. The last file in both sets has the same SHA-256 digest. The other four differ. Your cache may reuse additional chunks.

To compare the same files in a terminal, install the [Hugging Face CLI extension](https://github.com/paul-cch/hf-gguf). It uses the same index and downloads no model weights.

```sh
hf extensions install paul-cch/hf-gguf
hf gguf diff unsloth/DeepSeek-V4.1-Flash-1214-GGUF:UD-IQ1_S UD-IQ1_M
```

IQ3_S and Q3_K use the same space. [Compare their CPU time](https://paul-cch.github.io/which-gguf/expert-cpu/) in a synthetic benchmark of nine formats, or run the same test locally.

## Use your own files

Choose **Local file or Hub URL** under A or B. For split files, select all parts together. The local reader opens up to 32 MiB at the start of the first file and 1 MiB from each later file. Your files stay on your machine. The [offline version](https://github.com/paul-cch/which-gguf/releases/download/gguf-diff-v1.1/gguf-diff.html) includes the catalog and reader.

For a public Hub file, the browser requests a file listing first. Choose **Read headers** to request up to 20 MiB from the first file and 256 KiB from each later one. Small inputs may fit entirely within those limits. The reader needs a current browser with WebAssembly memory64 support.

You can copy a link to a catalog pair or a tensor group. Custom files and search terms stay out of shared links. The CSV includes tensor names, so review it before sharing.

## What the headers tell us

We matched tensor names and shapes across 2,185 GGUF builds from the 23 December 2026 [Which GGUF? dataset](https://huggingface.co/datasets/paulccg/which-gguf). The catalog covers 115 model names and contains no model weights. Equal shapes and formats can still hold different values. Measuring quality or speed requires running the model.

[Get all 1,209,147 tensor records](https://github.com/paul-cch/which-gguf/releases/download/gguf-diff-v1.0/tensor_layouts.parquet) · [Check RAM before downloading](https://huggingface.co/spaces/paulccg/which-gguf) · [Source and method](https://github.com/paul-cch/which-gguf/tree/main/tools/gguf_diff) · [Reader licenses](https://huggingface.co/spaces/paulccg/gguf-diff/blob/main/engine-licenses.txt)
