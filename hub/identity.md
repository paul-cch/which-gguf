---
title: GGUF ID · Ollama and Hugging Face file finder
emoji: 🔎
colorFrom: green
colorTo: yellow
sdk: static
app_file: index.html
license: mit
short_description: Identify GGUF files, look up Ollama IDs and reuse downloads
thumbnail: https://huggingface.co/spaces/paulccg/ollama-gguf-finder/resolve/main/cover.png
tags:
  - gguf
  - ollama
  - llama-cpp
  - local-llm
  - sha256
  - quantization
  - offline
datasets:
  - paulccg/which-gguf
models:
  - Qwen/Qwen3-Embedding-0.6B-GGUF
  - unsloth/Qwen4-35B-A3B-GGUF
  - unsloth/DeepSeek-V4.1-Flash-1214-GGUF
---

# Which model is this file?

Drop a renamed GGUF into the app to find its original filename and publisher. Choose all the parts of a split model to check what’s missing. Your browser reads the bytes locally. Nothing gets uploaded.

[Open GGUF ID](https://paul-cch.github.io/which-gguf/identify/) · [Save the offline page](https://huggingface.co/spaces/paulccg/ollama-gguf-finder/resolve/main/index.html?download=true) · [Download the Python tool](https://huggingface.co/spaces/paulccg/ollama-gguf-finder/resolve/main/gguf-id.pyz?download=true) · [Checksums](https://huggingface.co/spaces/paulccg/ollama-gguf-finder/blob/main/SHA256SUMS)

## What does an Ollama ID tell you?

Run `ollama list` and paste an ID into **Checksum or Ollama ID**. Try `ac6da0dfba84` without installing anything. It identifies the manifest for `qwen3-embedding:0.6b`. The model layer inside has the same length and SHA-256 as [Qwen’s 639 MB Q8_0 GGUF](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF/blob/370f27d7550e0def9b39c1f16d3fbaa13aa67728/Qwen3-Embedding-0.6B-Q8_0.gguf).

To check the actual bytes, run `ollama show --modelfile qwen3-embedding:0.6b` with your tag. Look for the file after `FROM` and choose it in the app. You can also use Python 3.9 or later.

```sh
python3 -I gguf-id.pyz --lookup ac6da0dfba84
python3 -I gguf-id.pyz ./renamed.blob
```

## Which parts can you keep?

Changing quantization can leave several files untouched. Two examples from Unsloth’s published checksums illustrate the difference.

| Already have → want | Matching parts | Shared files | Still needed |
| --- | ---: | ---: | ---: |
| [Qwen4 35B A3B](https://paul-cch.github.io/which-gguf/identify/#reuse) · UD-IQ2_XXS → UD-Q4_K_M | 1 of 2 | 11.52 GB | 23.66 GB |
| [DeepSeek V4.1 Flash 1214](https://paul-cch.github.io/which-gguf/identify/#reuse?repo=unsloth%2FDeepSeek-V4.1-Flash-1214-GGUF%40d84dcdef7b153330554f89c54070152486b12b8f&have=Q8_0%2FDeepSeek-V4.1-Flash-1214-Q8_0-00001-of-00009.gguf&want=UD-Q8_K_XL%2FDeepSeek-V4.1-Flash-1214-UD-Q8_K_XL-00001-of-00009.gguf) · Q8_0 → UD-Q8_K_XL | 8 of 9 | 305.62 GB | 202.76 GB |

**DeepSeek V4.1 Flash 1214 on stock llama.cpp.** If you have Q8_0, keep it. UD-Q8_K_XL changes just part 8 to an MXFP8 table that stock llama.cpp can’t read correctly. If you have UD-Q8_K_XL, [Unsloth explains how to load a Q8_0 or BF16 table with `--ple`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/blob/d84dcdef7b153330554f89c54070152486b12b8f/engram/README.md#mxfp8-note).

Open **Compare downloads** and choose a repository and two builds. Expand **Check individual files** to check your copies. On Linux and macOS, the [Python tool](https://github.com/paul-cch/which-gguf/tree/main/tools/identity#keep-the-parts-that-match) can create symbolic links to verified parts in a new directory. You choose whether to run the separate command for the rest.

The comparison counts whole files with equal lengths and full SHA-256 values. A download client may also reuse smaller chunks. Matching weights can come with different settings, licenses or templates. Check the original publisher before opening any file.

## Coverage

The 23 December 2026 snapshot includes [23,926 Hub paths](https://huggingface.co/datasets/paulccg/which-gguf/viewer/gguf_files/train), [216 Ollama tags](https://huggingface.co/datasets/paulccg/which-gguf/viewer/ollama_layers/train) and [10,657 comparisons](https://huggingface.co/datasets/paulccg/which-gguf/viewer/gguf_reuse/train). Tags can move. A missing result may simply mean this sample lacks your version. You can still compare a local file with a checksum you trust.

[Source and methods](https://github.com/paul-cch/which-gguf/tree/main/tools/identity) · [Check RAM before downloading](https://huggingface.co/spaces/paulccg/which-gguf) · [Check a GGUF header](https://paul-cch.github.io/which-gguf/inspect.html)

This independent tool includes no model weights. The code and hash-wasm library use the MIT license. The offline page includes the library and font notices. The compiled metadata is available under [CC0](https://huggingface.co/datasets/paulccg/which-gguf/blob/main/LICENSE.md).
