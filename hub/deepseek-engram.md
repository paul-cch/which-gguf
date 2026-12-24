---
license: mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1214
base_model_relation: quantized
library_name: gguf
inference: false
thumbnail: https://huggingface.co/paulccg/DeepSeek-V4.1-Flash-1214-Engram-PTQ1_0-GGUF/resolve/main/cover.png
tags:
- gguf
- llama-cpp
- deepseek-v4
- engram
- quantization
- ptq1_0
- local-llm
---

# DeepSeek V4.1 Flash 1214 · 43.01 GB Engram table for llama.cpp

**Keep the main weights. Skip the large lookup shard.** With [Unsloth’s UD-Q4_K_XL](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/d84dcdef7b153330554f89c54070152486b12b8f/UD-Q4_K_XL), this experimental table brings a fresh download from 506.85 GB to **340.96 GB**. If you have those weights already, the extra download is 43.01 GB.

This repository contains **one optional lookup table**. It needs the main model to generate text. The conversion is lossy. We verified the complete input and output hashes, tested CPU lookups and measured how the values change in two layers. These tests do not establish answer quality. Keep a working table if you want to compare results.

[Choose your build and see which file to skip](https://paul-cch.github.io/which-gguf/deepseek-v4-1-flash/#build=UD-Q4_K_XL&table=PTQ1_0&ctx=32768&kv=f16&have=0) · [Download the table](https://huggingface.co/paulccg/DeepSeek-V4.1-Flash-1214-Engram-PTQ1_0-GGUF/resolve/main/DeepSeek-V4.1-Flash-1214-Engram-PTQ1_0.gguf_file) · [Converter and tests](https://github.com/paul-cch/which-gguf/tree/main/tools/deepseek)

![The UD-Q4_K_XL weights stay at 297.95 GB. The complete download falls from 506.85 GB with Q8_0 to 340.96 GB with PTQ1_0.](./cover.png)

## Disk space

| Main weights | Skip this part | Bundled download | With PTQ1_0 | Difference |
| --- | ---: | ---: | ---: | ---: |
| UD-IQ1_S | 5 of 5 | 232.98 GB | 165.39 GB | 67.59 GB smaller |
| UD-Q4_K_XL | 8 of 9 | 506.85 GB | 340.96 GB | 165.89 GB smaller |
| UD-Q8_K_XL | 8 of 9 | 508.38 GB | 348.63 GB | 159.75 GB smaller |

Only the numbered table shard changes. For UD-Q4_K_XL, **keep part 9**. It contains weights the model needs. Keeping both tables takes an extra 43.01 GB beside the original build. Allow space for temporary files. GB is decimal.

The original MXFP8 table in UD-Q8_K_XL has a [compatibility problem in stock llama.cpp](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/blob/d84dcdef7b153330554f89c54070152486b12b8f/engram/README.md#mxfp8-note). Use a compatible replacement such as Unsloth’s Q8_0 or IQ4_NL, or try this smaller experimental file.

## Use your existing files

Use the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli), Linux and [llama.cpp b13638](https://github.com/ggml-org/llama.cpp/releases/tag/b13638). This example expects the eight main files inside `./DeepSeek-1214/UD-Q4_K_XL/`. Set `dir` to the parent of that folder. Keep the table’s `.gguf_file` suffix and pass the path with `--ple`.

```sh
dir="./DeepSeek-1214"
table="DeepSeek-V4.1-Flash-1214-Engram-PTQ1_0.gguf_file"
hf download paulccg/DeepSeek-V4.1-Flash-1214-Engram-PTQ1_0-GGUF \
  --revision 23f66c04cdcf45950005a072502ba014b90d5281 \
  "$table" --local-dir "$dir" &&
echo "ea56ccb27a674f662025b2a9f7c71f252f198880d8a73d4d2c084692831f1ecd  $dir/$table" | sha256sum --check -
```

**Only if you need the main weights**, run this in the same shell. It downloads 297.95 GB and excludes the original table.

```sh
hf download unsloth/DeepSeek-V4.1-Flash-1214-GGUF \
  --revision d84dcdef7b153330554f89c54070152486b12b8f \
  --include "UD-Q4_K_XL/*.gguf" \
  --exclude "UD-Q4_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-00008-of-00009.gguf" \
  --local-dir "$dir"
```

Start the local CPU server after both downloads have finished. At 32K context the planned buffers total 317.77 GiB, including the 40.06 GiB table. This figure excludes the OS and runtime overhead. The OS can load the table a page at a time, so the file size alone cannot predict resident memory or speed.

```sh
llama-server \
  -m "$dir/UD-Q4_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-00001-of-00009.gguf" \
  --ple "$dir/$table" \
  --offline --no-repack -dev none -ngl 0 -fa on \
  -c 32768 -ctk f16 -ctv f16 -b 512 -ub 128 \
  -t 4 -np 1 --jinja --host 127.0.0.1
```

[All 264 PTQ1_0 memory plans](./plans.csv) · [Main shard sizes and SHA-256 values](./sources.json) · [Verify the table](./SHA256SUMS)

## How much information changes?

The source is [Unsloth’s 202.76 GB MXFP8 export](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/blob/d84dcdef7b153330554f89c54070152486b12b8f/engram/DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file). We fit a scale and ternary codes to each group of 128 numbers. Each 256-value row now uses 56 bytes. Across all 768,022,850 rows, the relative root mean square error was 0.43280. A value of zero would mean perfect reconstruction.

We also selected lookups from 8,192 WikiText-2 tokens. The comparison below uses the same source rows and the same PTQ1_0 storage format with two encoders. Lower error is better. The stock column uses llama.cpp’s reference PTQ1_0 encoder. We did not measure the bundled Q8_0 table in this comparison.

| Relative error vs decoded MXFP8 | This file | Stock PTQ1_0 |
| --- | ---: | ---: |
| 393,216 row lookups, including repeats | 0.43278 | 0.76739 |
| Projected keys, layers 1 and 14 pooled | 0.21209 | 0.22154 |
| Projected values, layers 1 and 14 pooled | 0.41811 | 0.73574 |

The key result varied by layer. At layer 14, stock PTQ1_0 had slightly lower key error, 0.20728 versus 0.20834. The test stops before the gate mixes the result into the hidden state. It cannot say which file gives a better reply. The memory checks used the actual replacement table and sparse main files with real headers. We have not tested GPU inference.

[Conversion](./conversion.json) · [CPU audit of 321,012 rows](./audit.json) · [Per-layer results](./projection.json) · [Reproduce the checks](https://github.com/paul-cch/which-gguf/blob/main/tools/deepseek/replay.md)

## Credits

[DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) released the original model under the [MIT license](./LICENSE). [Unsloth](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) exported the GGUF source. Which GGUF? independently converted the standalone table to PTQ1_0. See the [notice](./NOTICE) for revisions and changes.
