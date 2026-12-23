---
license: other
license_name: mistral-5-ecosystem-open-weight-license
license_link: LICENSE.md
base_model: mistralai/NemoChonk-Nano-95B-A7B-Preview
base_model_relation: quantized
library_name: gguf
pipeline_tag: image-feature-extraction
inference: false
tags:
- gguf
- llama-cpp
- mmproj
- nemochonk
- mistral-5
- vision-encoder
- quantization
- local-llm
---

# Mistral 5 Nano Preview · Vision under 1 GiB

[**Download the vision GGUF**](https://huggingface.co/paulccg/NemoChonk-Nano-95B-A7B-Preview-mmproj-GGUF/resolve/main/mmproj-NemoChonk-Nano-95B-A7B-Preview-Mixed-Q4_K_M.gguf?download=true) · [Plan total RAM with your text file](https://paul-cch.github.io/which-gguf/mistral-5-nano/?build=unsloth%2FUD-IQ2_XXS&ctx=4096&kv=f16&vision=7&cap=256#images) · [SHA-256](./SHA256SUMS)

Already have a NemoChonk Nano 95B A7B Preview text GGUF? This experimental file adds the image encoder and projector for llama.cpp. Skip it if you only use text. It cannot answer questions on its own.

The file is **1,073,666,624 bytes**, just under 1 GiB. At a 256-token image limit, llama.cpp plans **1,122 MiB** of additional CPU memory. That saves **719 MiB** against ggml-org’s Q8_0 and **2,195 MiB** against Unsloth’s BF16. Lower precision changes the image vectors. We measured the differences on 28 images and haven’t tested generated answers.

![At a 256-token image limit, BF16 needs 3,317 MiB, Q8 needs 1,841 MiB and Mixed needs 1,122 MiB in CPU buffers for vision.](./memory.png)

## How much room do I need?

| Vision file | Download | 256-token image limit | Default limit |
|---|---:|---:|---:|
| Mixed | 1,023.93 MiB | 1,122 MiB | 1,836 MiB |
| [ggml-org Q8_0](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/f3fb9c7ea5b4f026692ac12c81666e7692a6ed2b/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf) | 1,742.54 MiB | 1,841 MiB | 2,555 MiB |
| [Unsloth BF16](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/230bd63684ec5070de38c6feecec8ce2767de429/mmproj-BF16.gguf) | 3,219.11 MiB | 3,317 MiB | 4,032 MiB |

[All 18 memory plans](./memory.csv) use llama.cpp b13638 on a Linux CPU with Flash Attention. The default allows 2,116 patches. A smaller limit can lose fine detail. Leave space for the text model, context, runtime and OS. We haven’t measured peak RAM, VRAM or speed.

## Run locally

Review the [Mistral license](./LICENSE.md) first. Use the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) and [llama.cpp b13638](https://github.com/ggml-org/llama.cpp/releases/tag/b13638). Point `text` at your text file. This Linux example uses [Unsloth’s UD-IQ2_XXS](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/230bd63684ec5070de38c6feecec8ce2767de429/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf).

```sh
text=./NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf
proj=mmproj-NemoChonk-Nano-95B-A7B-Preview-Mixed-Q4_K_M.gguf
hf download paulccg/NemoChonk-Nano-95B-A7B-Preview-mmproj-GGUF "$proj" SHA256SUMS LICENSE.md --revision v1.0 --local-dir ./vision &&
(cd vision && sha256sum --check SHA256SUMS) &&
llama-server -m "$text" --mmproj "./vision/$proj" --image-max-tokens 256 \
  --no-mmproj-offload --fit off -ngl 0 -np 1 -fa on -ub 128 -b 512 -c 4096 \
  -ctk f16 -ctv f16 --no-repack --cache-ram 0 --host 127.0.0.1 --port 8080
```

Open `http://127.0.0.1:8080` and attach an image. If you have another text build, [check the chat template](https://huggingface.co/spaces/paulccg/mistral-5-nano-gguf-check) and get its download command. The experiment below ran only the vision side. The example server command still needs a test with the full language weights.

## How close were the image features?

We compared **6,590 patch vectors per file** against Unsloth BF16 at the 256-token limit. Each patch has 3,072 values. We excluded row separators, averaged cosine similarity across patches in each image and gave each image equal weight. A value of 1 means the vectors point in the same direction. It does not imply matching text answers.

| Images | Mixed mean cosine | Q8_0 mean cosine |
|---|---:|---:|
| 24 ChartQA charts | 0.96090 | 0.98502 |
| 4 scikit-image examples | 0.96743 | 0.99114 |
| All 28 | **0.96183** | **0.98590** |

Q8_0 was closer to BF16 on all 28 images. If you have the memory, start with Q8_0. The lowest image mean was 0.92787 for Mixed and 0.95859 for Q8_0. The comparison includes differences between publishers. [Inspect every image](./features.csv) or [read the test procedure](https://github.com/paul-cch/which-gguf/blob/5a72db9e27dc4f3935400b6e82441dcf11378512/tools/nemo/fit.md#compare-the-image-features).

## What changed in the file?

We started from Unsloth’s BF16 vision file. Eight separate calibration images supplied [input channel statistics](./calibration/means.tsv.gz). We [scored five encodings](./calibration/scores.csv) on 192 rows per matrix and [selected the formats](./calibration/fit.tsv) under the 1 GiB budget. The file mixes 91 Q4_K, 99 Q5_K and 22 IQ4_XS matrices. Both final projection matrices use Q5_K.

An independent decoder checked all 1,651,507,200 converted weights. The 65 F32 tensors stayed byte-identical. [Verification](./verification.json) · [Rebuild the file](https://github.com/paul-cch/which-gguf/blob/5a72db9e27dc4f3935400b6e82441dcf11378512/tools/nemo/fit.md) · [Source](https://github.com/paul-cch/which-gguf/tree/5a72db9e27dc4f3935400b6e82441dcf11378512/tools/nemo)

## Credits and terms

**Attribution notice: 2026 - Mistral**. This independent conversion of [Mistral’s model](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/001e8a39c5a0559a4da5683056bcc5547f0a2a18) uses the [Mistral 5 Ecosystem Open-Weight License](./LICENSE.md). The full notice is also in the GGUF header. Sections 2 and 3 cover model-as-a-service businesses, licensees and affiliates with aggregate revenue over US$1 billion in any consecutive 12 months, and exceptions. Review the terms before use or redistribution.

Thanks to Unsloth for the BF16 conversion, ggml-org for llama.cpp and the Q8_0 comparison, [ChartQA](https://huggingface.co/datasets/HuggingFaceM4/ChartQA) and [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html) for the evaluation inputs. This repository distributes no example images or text-model weights.
