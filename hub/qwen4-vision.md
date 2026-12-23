---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
pipeline_tag: image-feature-extraction
library_name: gguf
inference: false
datasets:
- HuggingFaceM4/ChartQA
- paulccg/which-gguf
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

[**Download the GGUF**](https://huggingface.co/paulccg/Qwen4-35B-A3B-mmproj-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf) · [Plan RAM for both files](https://paulccg-which-gguf.static.hf.space/vision.html) · [See the comparison](https://paul-cch.github.io/which-gguf/qwen4-vision/#answers) · [Reproduce the conversion](https://github.com/paul-cch/which-gguf/tree/main/tools/vision)

Already have a Qwen4-35B-A3B text GGUF? This file adds image input in llama.cpp. It contains the vision encoder and projector only. You need the matching text model to generate answers. Text-only users can skip the download.

The file is **116.65 MiB smaller** than [ggml-org’s Q8_0](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/blob/3491e7cd686ae33d406931faf76db98fc6cb9c06/mmproj-Qwen4-35B-A3B-Q8_0.gguf). All 110 linear weight matrices use Q8_0, including 27 matrices that would otherwise stay in F16.

On [100 chart questions](https://paul-cch.github.io/which-gguf/qwen4-vision/#answers), Qwen4 gave the same answer with both Q8 files 94 times. The 469 MiB file and the original BF16 file each got 87 right with a 5% numerical tolerance. One answer improved and one got worse. This small sample cannot establish equal accuracy.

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

For a terminal estimate, install the [hf gguf extension](https://github.com/paul-cch/hf-gguf#install). This checks a 32 GiB CPU budget with 2 GiB reserved. It only downloads sizing data.

```sh
hf gguf unsloth/Qwen4-35B-A3B-GGUF:UD-Q3_K_XL -m 32 --reserve 2 -c 32K --vision --projector 84d7ea5a31ad9db1295e4d0a3034d199c35f0c883f88948f96d4a127d2d1399c
```

## Why adding 48 channels saves space

Q8_0 stores groups of 32 values. Each row of the original feed-forward down projection contains 4,304 values, leaving half a group. Keeping those 27 matrices in F16 costs 255.34 MiB.

This conversion widens each feed-forward layer to 4,352 channels, which also accommodates 256-value blocks. The extra rows, biases and columns start at zero. The new channels contribute nothing to the output before quantization. The language model stays unchanged. There was no additional training.

## What changed on real chart questions?

We ran the full [Unsloth UD-Q3_K_XL text model](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q3_K_XL) with each projector. The 100 questions cover 99 charts from [ChartQA](https://aclanthology.org/2022.findings-acl.177/). We chose the sample and [published the protocol](https://github.com/paul-cch/which-gguf/blob/fd85ed7/tools/vision/chartqa.md) before scoring.

| Projector | Exact matches | Relaxed matches | Human, relaxed | Machine, relaxed | Answers changed from BF16 |
|---|---:|---:|---:|---:|---:|
| Unsloth BF16 | 81 | 87 | 40 / 50 | 47 / 50 | 0 |
| ggml-org Q8 | 80 | 85 | 39 / 50 | 46 / 50 | 6 |
| **This Q8** | **82** | **87** | **41 / 50** | **46 / 50** | **6** |

We ignore case and surrounding spaces. Relaxed scoring allows a 5% difference for nonzero numbers and interprets percentages as fractions. For example, a prediction of 98 counts for a target of 100 only under relaxed scoring. In a separate [direct comparison of the two Q8 files](https://github.com/paul-cch/which-gguf/blob/main/data/qwen4-chartqa-q8.json), all six changes were on human-written questions.

The test used llama.cpp b13638 on a Linux CPU, four threads, a 4,096-token context and up to 1,024 image tokens. We used greedy decoding with reasoning off. No response reached the 64-token limit. The sample covers 4% of the test split and one quantized text model. For small labels, numbers or coordinates, try both files on your own images.

[Compare each question](https://paul-cch.github.io/which-gguf/qwen4-vision/#answers) · [Download all 300 scores](https://huggingface.co/paulccg/Qwen4-35B-A3B-mmproj-GGUF/resolve/main/results.csv) · [Reproduce the check](https://github.com/paul-cch/which-gguf/blob/main/tools/vision/chartqa.md)

## What changed inside the encoder?

Across 12 [scikit-image samples](https://scikit-image.org/docs/stable/api/skimage.data.html), adding the zero channels to BF16 reproduced all 3,992 image tokens byte for byte. A separate NumPy calculation reproduced all 110 Q8 matrices in this download. Compression changed the actual image vectors.

| Vision file | Mean cosine | Lowest token cosine | Mean relative error |
|---|---:|---:|---:|
| ggml-org Q8 | 0.99889 | 0.52179 | 3.44% |
| This Q8 | 0.99839 | 0.53691 | 4.25% |

Each image counts equally in the means. Cosine similarity compares each 2,048-value image vector with the matching vector from the original BF16 encoder. One means the vectors point in the same direction. The weakest token can differ considerably even when the average is close to one. These numbers measure image features. They do not predict OCR accuracy.

[Explore the token map](https://paul-cch.github.io/which-gguf/qwen4-vision/) · [Download the 12-image comparison](https://huggingface.co/paulccg/Qwen4-35B-A3B-mmproj-GGUF/resolve/main/features.csv) · [Original three-image pilot](https://huggingface.co/paulccg/Qwen4-35B-A3B-mmproj-GGUF/resolve/main/benchmark.csv)

## Source and credit

[Which GGUF?](https://huggingface.co/spaces/paulccg/which-gguf) is an independent open-source memory calculator. This community conversion uses [Qwen’s original model](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [Unsloth’s BF16 GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF). See the [changes and attribution](https://huggingface.co/paulccg/Qwen4-35B-A3B-mmproj-GGUF/blob/main/NOTICE), [Apache 2.0 license](https://huggingface.co/paulccg/Qwen4-35B-A3B-mmproj-GGUF/blob/main/LICENSE) and [source code](https://github.com/paul-cch/which-gguf/tree/main/tools/vision).

If this saved you a download, a like helps other people find the file. If you compare the results, the most useful details are the text GGUF, llama.cpp build, backend and an example others can reproduce with a public image. Please leave private prompts and file paths out of reports.
