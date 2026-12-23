---
license: apache-2.0
base_model: meta-models/Muse-Glimmer-1.5-30B
base_model_relation: quantized
pipeline_tag: image-feature-extraction
library_name: gguf
inference: false
tags:
- gguf
- llama-cpp
- muse-glimmer
- mmproj
- vision-encoder
- quantization
- multimodal
- local-llm
---

# Muse Glimmer 1.5 30B · Smaller vision files for llama.cpp

[**Download Compact**](https://huggingface.co/paulccg/Muse-Glimmer-1.5-30B-mmproj-GGUF/resolve/main/mmproj-Muse-Glimmer-1.5-30B-Compact-IQ4_XS.gguf) · [**Download Wide**](https://huggingface.co/paulccg/Muse-Glimmer-1.5-30B-mmproj-GGUF/resolve/main/mmproj-Muse-Glimmer-1.5-30B-Wide-IQ4_XS.gguf) · [**Check total RAM**](https://paul-cch.github.io/which-gguf/muse-glimmer/?vision=compact&cap=256)

Already have a Muse Glimmer 1.5 30B text GGUF? Choose **one** of these files to add image input. Each contains the vision encoder and projector. If you only use text, skip both.

**Compact** cuts the download from 1.66 GB to just under 1 GB. With an image limit of 256 tokens, llama.cpp plans **1,013 MiB** for the vision weights and work buffers together. The text model and its context need additional RAM.

**Wide** uses another 70 MiB and avoids Q3_K. It stayed closer to BF16 on all four images we checked. Both are experimental. If you have the space, [Meta’s original INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/blob/916bf4e6737f6e99751310a7d4c569f21da516aa/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf) had the closest image features of the three. The comparison of generated chart answers is still running.

## What fits

| Vision file | File size | CPU plan at 256 image tokens | CPU plan at 1,024 |
|---|---:|---:|---:|
| Compact | 953.67 MiB | 1,013 MiB | 1,216 MiB |
| Wide | 1,023.98 MiB | 1,084 MiB | 1,286 MiB |
| Meta INT4 | 1,587.19 MiB | 1,647 MiB | 1,850 MiB |
| Unsloth BF16 | 3,674.30 MiB | 3,734 MiB | 3,937 MiB |

[All 42 vision plans](./memory.csv) use the CPU backend of llama.cpp b13638 with Flash Attention. The default cap is 1,024. A smaller limit saves memory but can make small text harder to read. These are buffer estimates. We haven't measured peak VRAM or tested CUDA.

## Run with your existing text file

Use the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) and [llama.cpp b13638](https://github.com/ggml-org/llama.cpp/releases/tag/b13638). This Linux example downloads Compact, checks its SHA-256 and starts a local server. Point `text` at your text GGUF.

```sh
text=./Muse-Glimmer-1.5-30B-IQ3_XXS.gguf
proj=mmproj-Muse-Glimmer-1.5-30B-Compact-IQ4_XS.gguf
hf download paulccg/Muse-Glimmer-1.5-30B-mmproj-GGUF "$proj" SHA256SUMS --revision ce2abee3e0165d1fe48ec8925582f4813790cdad --local-dir ./vision
(cd vision && grep -F "  $proj" SHA256SUMS | sha256sum --check -) &&
llama-server -m "$text" --mmproj "./vision/$proj" --image-max-tokens 256 \
  --no-mmproj-offload --fit off -ngl 0 -np 1 -fa on -ub 128 -b 512 -c 4096 \
  -ctk f16 -ctv f16 --no-repack --cache-ram 0 --host 127.0.0.1 --port 8080
```

Open `http://127.0.0.1:8080` and attach an image. For Wide, change `Compact` to `Wide` in the file name. If you need the text model, [the calculator](https://paul-cch.github.io/which-gguf/muse-glimmer/?model=magnitudedev%2FIQ3_XXS&vision=compact&ctx=4096#commands) gives commands for [Magnitude’s IQ3_XXS](https://huggingface.co/magnitudedev/Muse-Glimmer-1.5-30B-GGUF/tree/a0b873f58bfa56735dbf948ca50f84178e1c7754/IQ3_XXS) and 58 other builds. It can also include Meta’s DFlash-2 draft model.

## What changed in the images?

We ran the full vision encoder on four images outside calibration. We compared each image token’s 6,656 values with the corresponding BF16 vector, then averaged the token cosines within each image. One means the vectors point in the same direction. Individual tokens can be much further apart. [The CSV](./features.csv) includes the worst token, fifth percentile and relative error for every image.

| Input | Tokens | Meta INT4 | Compact | Wide |
|---|---:|---:|---:|---:|
| Scanned page | 98 | 0.9905 | 0.9580 | 0.9640 |
| Cat | 187 | 0.9732 | 0.9407 | 0.9616 |
| Camera | 324 | 0.9783 | 0.8788 | 0.9619 |
| Hubble deep field | 255 | 0.9758 | 0.9300 | 0.9638 |
| **Mean across images** | | **0.9795** | **0.9269** | **0.9628** |

The test used the default image limit. It does not measure OCR accuracy or answer quality. The Meta INT4 and Unsloth BF16 files also differ in `mm.2.weight` even though both store it in BF16. The INT4 comparisons include that difference.

## Rebuild or inspect

Both files start from [Unsloth’s BF16 GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/blob/3fd47b689ebdc2e160b537717cae869a85e1811a/mmproj-Muse-Glimmer-1.5-30B-BF16.gguf). We measured the input to each matrix on eight sample images and used those measurements to choose formats under two byte budgets. IQ4_XS is the largest group by bytes. Both use a mix of formats. The final three projection matrices use Q5_K.

1. [Calibration statistics and layouts](https://huggingface.co/paulccg/Muse-Glimmer-1.5-30B-mmproj-GGUF/tree/main/calibration) include the per-channel mean squares, all 1,515 candidate scores and both assignments. The images came from [scikit-image 0.26.0](https://scikit-image.org/docs/stable/api/skimage.data.html).
2. [Build commands and scoring protocol](https://github.com/paul-cch/which-gguf/tree/13da2abc0e1fcb5cd7f4c7a0f5c038ef9698c589/tools/glimmer) cover the conversion and the planned ChartQA evaluation.
3. [Verification](./verification.json) covers all 810 tensors. Two CPU builds from the same calibration produced identical [SHA-256 digests](./SHA256SUMS). We also decoded all 1,917,321,216 converted weights in each file with gguf-py and checked the 507 unchanged tensors byte for byte.

## Longer contexts

The text cache can cost more memory than the whole vision encoder. The [interactive chart](https://paul-cch.github.io/which-gguf/muse-glimmer/) shows all four cache formats from 2K to 1M context. Smaller caches can change answers.

![At 256K, Glimmer plans 3.34 GiB for F16 KV, 1.78 GiB for Q8, 1.36 GiB for Q8 keys and Q4 values, and 0.94 GiB for Q4.](./memory.png)

[Original model by Meta Superintelligence Labs](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) · [Apache 2.0](./LICENSE) · [Usage policy](./USAGE_POLICY.md) · [Credits and changes](./NOTICE)

This community conversion is independent of Meta and Unsloth. The model can misread images and invent details. Check important answers against the source.
