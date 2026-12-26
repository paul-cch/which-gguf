---
base_model: FermionResearch/Neutrino-2
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
license: other
license_name: fermion-community-license-1.1
license_link: LICENSE.md
tags:
  - gguf
  - neutrino-2
  - fermion-research
  - inkling2-loop
  - mixture-of-experts
  - llama-cpp
  - cpu
  - avx2
  - vulkan
  - linux
  - trellis
  - quantization
---

# Neutrino-2 · 5.23 GB on Linux

[Check RAM](https://paul-cch.github.io/which-gguf/neutrino-cpu/) · [CPU timing test](https://paul-cch.github.io/which-gguf/neutrino-cpu/#speed) · [Try image input](#can-it-read-an-image) · [Check Vulkan](#can-i-use-vulkan) · [Get the CPU build](https://github.com/paul-cch/which-gguf/releases/tag/neutrino-cpu-v1.0.0) · [Download the GGUF](https://huggingface.co/paulccg/Neutrino-2-Trellis/resolve/v1.0/Neutrino-2-Trellis.gguf) · [Build from source](https://github.com/paul-cch/which-gguf/tree/neutrino-cpu-v1.0.0/tools/neutrino/packed#build-the-runtime)

**This GGUF needs a custom llama.cpp build.** Try the 9.16 MB CPU package or [check your Vulkan driver](#can-i-use-vulkan) before downloading the weights. It runs on x86-64 CPUs with AVX2, FMA, F16C and SSE4.2. If you want stock llama.cpp, use the [18.65 GB Q5_0 version](https://huggingface.co/paulccg/Neutrino-2-GGUF) instead.

This is an independent conversion of [Neutrino-2 by Fermion Research](https://huggingface.co/FermionResearch/Neutrino-2). Powered by Neutrino, Fermion Research

## How much RAM?

| Context with F16 cache | This 5.23 GB file | Q5_0 on stock llama.cpp |
|---|---:|---:|
| 2,048 tokens | 5,443 MiB | 18,239 MiB |
| 8,192 tokens | 5,639 MiB | 18,430 MiB |
| 32,768 tokens | 6,409 MiB | 19,198 MiB |
| 131,072 tokens | 9,474 MiB | 22,270 MiB |

These are `llama-fit-params` estimates for weights, context and compute. Leave extra RAM for loading, the tokenizer, your OS and apps. I tested short replies at 2K with F16. I haven’t tested long-context accuracy. [Compare all 126 plans](https://paul-cch.github.io/which-gguf/neutrino-cpu/) or [download the packed CPU table](cpu-fit.csv).

**Using an 8 GiB machine?** With 2 GiB set aside, the 32K estimate drops from 6.26 GiB with F16 to 5.70 GiB with Q8. That leaves about 0.30 GiB for overhead beyond the buffers. [Try your own RAM and reserve](https://paul-cch.github.io/which-gguf/quick/#repo=paulccg/Neutrino-2-Trellis&quant=Trellis&ctx=32768&memory=8&reserve=2&kv=q8_0&device=cpu&rev=1ffaf9b3d2eb8e69c1c874052a2a0835ea418215) or [get the offline calculator and build scripts on GitHub](https://github.com/paul-cch/which-gguf).

## Run on Linux

Read the [Fermion Community License 1.1](LICENSE.md) first. Use a fresh directory. The package needs glibc 2.34 or newer, libstdc++ and libgomp. I built it on Ubuntu 22.04. It contains CPU binaries only. You can [inspect the code and build it yourself](https://github.com/paul-cch/which-gguf/tree/neutrino-cpu-v1.0.0/tools/neutrino/packed).

```sh
set -e
base=https://github.com/paul-cch/which-gguf/releases/download/neutrino-cpu-v1.0.0
curl -fLSs "$base/neutrino-linux-avx2.tar.gz" -o neutrino-linux-avx2.tar.gz
echo 'e312ec58e9b497160d05183deb51bad8f2deb74790af8ab40c334791da787f8b  neutrino-linux-avx2.tar.gz' | sha256sum -c -
tar -xzf neutrino-linux-avx2.tar.gz
cd neutrino-linux-avx2
./neutrino --version
```

If that works, download the **5,230,688,960-byte** file with the Hugging Face CLI. If you already have this GGUF, set `export MODEL=/path/to/Neutrino-2-Trellis.gguf` and skip the first line.

```sh
hf download paulccg/Neutrino-2-Trellis Neutrino-2-Trellis.gguf --revision v1.0 --local-dir .
./neutrino --verify
THREADS=2 CTX=2048 ./neutrino 'What is 17 + 25? Reply with just the number.'
```

I got `42`. Run `./neutrino` to chat or `./neutrino --server` for a local API at `127.0.0.1:8080`. Keep it local, as there is no authentication. The launcher defaults to four threads, a 2K context and thinking off. [API request and test commands](https://github.com/paul-cch/which-gguf/tree/neutrino-cpu-v1.0.0/tools/neutrino/packed#local-api-and-chat-checks)

## Can I use Vulkan?

On x86-64 Linux, the [22.65 MB Vulkan kit](https://github.com/paul-cch/which-gguf/tree/neutrino-vulkan-v1.0.0/tools/neutrino/vulkan) uses this same GGUF. You can try it before downloading the model. You’ll need an AVX2 CPU, the Vulkan loader and a driver. Daniel Oliveira’s [original port](https://github.com/danslo/neutrino2-vulkan/tree/b2f73316b31148bb974b6c102c0ff1600ea58b9e) reports results on a Radeon 8060S. I tested with software Vulkan on a CPU. I haven’t tested a physical GPU.

From the extracted `neutrino-linux-vulkan` directory, run each check separately.

```sh
./neutrino --list-devices
./neutrino --check
./neutrino --fit -c 8K -ngl 0,32,40,48,all
```

Look for your graphics card and all 392 comparisons passing. Check the host row even if you ask for all layers. With Mesa’s software driver, 140 cases were unsupported and 4,862 MiB of weights stayed on CPU. [Read the measurements and limitations](https://github.com/paul-cch/which-gguf/tree/neutrino-vulkan-v1.0.0/data/neutrino-2/packed#what-did-the-vulkan-check-find).

## Can it read an image?

Yes. I used the [Inkling 2 Mini Q8_0 projector](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/blob/0bdc580634ceac4c4d921f452777bf44228de9af/mmproj-Inkling-2-Mini-Q8_0.gguf) and the Linux package above. Trellis got **16 of 16** simple pictures right. [View each picture, the answer and the same prompt without an image](https://paul-cch.github.io/which-gguf/neutrino-cpu/vision/). These were large digits, shapes, colors and four short bar charts.

From the extracted `neutrino-linux-avx2` directory with the Trellis GGUF already in place, run these commands. The additional weights take 346 MB. The [Python tool](https://github.com/paul-cch/which-gguf/tree/neutrino-vision-v1.0.0/tools/neutrino/vision) uses Python 3.10+ and a private Unix socket.

```sh
set -e
release=https://github.com/paul-cch/which-gguf/releases/download/neutrino-vision-v1.0.0
curl -fLSs "$release/neutrino-image.pyz" -o neutrino-image.pyz
echo 'b362c002f6a278d934c506538486daedbe2840f3fb5ed35e2544094bcb4618bb  neutrino-image.pyz' | sha256sum -c -
hf download ggml-org/Inkling-2-Mini-GGUF mmproj-Inkling-2-Mini-Q8_0.gguf --revision 0bdc580634ceac4c4d921f452777bf44228de9af --local-dir .
python3 -I neutrino-image.pyz --example 9
```

I got `583`. To try your own local PNG or JPEG up to 8 MiB, use `python3 -I neutrino-image.pyz ./photo.jpg 'What do you see?'`. The runner checks both GGUFs and works offline. I haven’t tested the original Fermion runtime or the Q5_0 conversion with this projector.

## What I tested

I used seven short questions and repeated the addition question with streaming. All eight rendered prompts and token sequences matched the Transformers references. [Seven answers matched](chat.json) the expected strings. The model treated the four-character string `K7Q9` as copyrighted code and declined to copy it. It hit the 12-token cap. I confirmed the refusal at 32 tokens. [Q5_0](https://huggingface.co/paulccg/Neutrino-2-GGUF/blob/v1.0/direct.json) returned all eight expected strings. These checks are too small to rank model quality.

## How fast is the CPU package?

I measured **2.24 tokens/s with the AVX2 patch and 0.18 without it** on a Linux VM reporting an Intel Core i5-13500T. Both builds used four threads, the same Trellis weights and a 2K F16 context. Both need an AVX2 CPU. The reference includes Daniel Oliveira’s packed decoder. My patch changes the CPU kernels.

On a 52-token prompt about the Moon, processing the prompt took 6.04 seconds with the patch and 50.46 without it. Decoding the next 31 tokens took 13.83 seconds and 177.02 seconds respectively. These are medians across four pairs after a warm-up. They exclude loading. Other prompts, CPUs and thread counts can give different results.

Across eight prompts and repeat runs, both builds chose the same tokens. SHA-256 digests of the full 200,058-element score vectors matched at all 202 paired steps, including 140 repeats. An [earlier two-thread comparison](paired.json) also matched on 15 steps.

[Inspect all four pairs](https://paul-cch.github.io/which-gguf/neutrino-cpu/#speed) · [Measurements and checks](https://github.com/paul-cch/which-gguf/tree/neutrino-timing-v1.0.0/data/neutrino-2/packed/#how-fast-was-the-packed-model) · [Reproduce the test](https://github.com/paul-cch/which-gguf/tree/neutrino-timing-v1.0.0/tools/neutrino/packed#repeat-the-cpu-comparison)

## Conversion and terms

I used [Daniel Oliveira’s packed layout and four llama.cpp patches](https://github.com/danslo/neutrino2-vulkan/tree/b2f73316b31148bb974b6c102c0ff1600ea58b9e) with [Fermion’s original server file](https://huggingface.co/FermionResearch/Neutrino-2/tree/8b242b071c7ff77d34a57c42deb4450d36ce7c27). I checked that unpacking all 6,144 expert matrices restored the original bits. The GGUF keeps packed attention and tiered output, uses Q8_0 input embeddings and includes the model repository’s tokenizer and chat template. It has no speculative head, Fermion-KV or Fermion runtime.

[Convert a local copy](https://github.com/paul-cch/which-gguf/tree/neutrino-cpu-v1.0.0/tools/neutrino/packed#convert-the-original-file) · [1,051 tensor digests](conversion.json) · [SHA256SUMS](SHA256SUMS)

The GGUF and its recipients remain subject to the [Fermion Community License 1.1](LICENSE.md). Check eligibility, commercial registration and restrictions on using the materials, outputs or activations to improve other language models. Fermion Research based Neutrino-2 on [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) by Thinking Machines Lab. See [NOTICE](NOTICE), [the original Apache 2.0 license](LICENSE-APACHE-2.0.txt) and [my changes](CHANGES.txt).
