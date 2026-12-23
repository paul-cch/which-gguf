---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
pipeline_tag: image-feature-extraction
library_name: gguf
inference: false
tags:
- gguf
- llama-cpp
- mmproj
- qwen4
- vision-encoder
- multimodal
- quantization
- local-llm
---

# Qwen4-35B-A3B · 469 MiB Q8 vision projector

[**Download the GGUF**](https://huggingface.co/paulccg/Qwen4-35B-A3B-mmproj-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf) · [Check RAM for the text model](https://huggingface.co/spaces/paulccg/which-gguf) · [Reproduce the conversion](https://github.com/paul-cch/which-gguf/tree/main/tools/vision)

Already have a Qwen4-35B-A3B text GGUF? This file adds image input in llama.cpp. It contains the vision encoder and projector only. You need the matching text model to generate answers. Text-only users can skip the download.

The file is **116.65 MiB smaller** than [ggml-org’s Q8_0](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/blob/3491e7cd686ae33d406931faf76db98fc6cb9c06/mmproj-Qwen4-35B-A3B-Q8_0.gguf). All 110 linear weight matrices use Q8_0, including 27 matrices that would otherwise stay in F16.

![Qwen4 vision files take 861 MiB in BF16, 585.74 MiB in standard Q8 and 469.09 MiB in padded Q8](./vision.png)

## Run with an existing model

Use the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) and a recent [llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/b13638). This example downloads the projector and its checksum. Replace the model and image paths with your own. For a split model, point `-m` to the first shard and keep the others alongside it.

```sh
hf download paulccg/Qwen4-35B-A3B-mmproj-GGUF mmproj-Qwen4-35B-A3B-Q8_0.gguf SHA256SUMS --local-dir ./vision
(cd vision && sha256sum -c SHA256SUMS)
llama-cli -m ./Qwen4-35B-A3B.gguf --mmproj ./vision/mmproj-Qwen4-35B-A3B-Q8_0.gguf --image ./photo.jpg -p "Describe this image." -n 128 --single-turn
```

On macOS, use `shasum -a 256 -c SHA256SUMS` inside the vision directory. If you have little VRAM, try `--no-mmproj-offload` to run the encoder on the CPU.

| Vision file | Download | Planned CPU buffers |
|---|---:|---:|
| [Unsloth BF16](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/3260a77d6f04ad2a5b227b1915b6a1d148140fad/mmproj-BF16.gguf) | 861.00 MiB | 1,109.08 MiB |
| ggml-org Q8_0 | 585.74 MiB | 833.82 MiB |
| **Which GGUF? Q8_0** | **469.09 MiB** | **717.16 MiB** |

The CPU plan includes weights, work buffers and output space at the default 2,116 image-token cap in llama.cpp b13638 with Flash Attention enabled. Allow additional memory for the language model and its context. Device backends and peak memory can differ.

## Why adding 48 channels saves space

Q8_0 stores groups of 32 values. Each row of the original feed-forward down projection contains 4,304 values, leaving half a group. Keeping those 27 matrices in F16 costs 255.34 MiB.

This conversion widens each feed-forward layer to 4,352 channels, which also accommodates 256-value blocks. The extra rows, biases and columns start at zero. The new channels contribute nothing to the output before quantization. The language model stays unchanged. There was no additional training.

## What changed in the image features?

A first check used three [scikit-image samples](https://scikit-image.org/docs/stable/api/skimage.data.html) at their original sizes. The BF16 control with 48 extra channels reproduced all 454 projected image tokens byte for byte. Quantization changed the vectors. A separate NumPy calculation reproduced every Q8_0 matrix in the download.

| Image | Tokens | Mean cosine, ggml-org Q8 | Mean cosine, this Q8 | Lowest cosine, this Q8 |
|---|---:|---:|---:|---:|
| Scanned page | 72 | 0.99593 | 0.99535 | 0.72285 |
| Cat | 126 | 0.99955 | 0.99946 | 0.98350 |
| Camera | 256 | 0.99882 | 0.99883 | 0.92144 |

Cosine similarity compares each 2,048-value image vector with the matching vector from the Unsloth BF16 encoder. One means the vectors point in the same direction. Notice the single-token low on the scanned page. For small text or precise coordinates, compare with the original on examples from your own workload.

The test ran the real vision weights on a Linux x86-64 CPU with the matching text model’s header and vocabulary. It stopped before text generation. It does not establish OCR accuracy, answer quality, video performance, speed or GPU compatibility. [Per-image measurements](https://huggingface.co/paulccg/Qwen4-35B-A3B-mmproj-GGUF/resolve/main/benchmark.csv) include the relative size of the error and the input hashes.

## Source and credit

[Which GGUF?](https://huggingface.co/spaces/paulccg/which-gguf) is an independent open-source memory calculator. This community conversion uses [Qwen’s original model](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [Unsloth’s BF16 GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF). See the [changes and attribution](https://huggingface.co/paulccg/Qwen4-35B-A3B-mmproj-GGUF/blob/main/NOTICE), [Apache 2.0 license](https://huggingface.co/paulccg/Qwen4-35B-A3B-mmproj-GGUF/blob/main/LICENSE) and [source code](https://github.com/paul-cch/which-gguf/tree/main/tools/vision).

If this saved you a download, a like helps other people find the file. If you compare the results, the most useful details are the text GGUF, llama.cpp build, backend and an example others can reproduce with a public image. Please leave private prompts and file paths out of reports.
