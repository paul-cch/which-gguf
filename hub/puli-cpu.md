---
license: other
license_name: no-anthropic-license-v1.0
license_link: https://huggingface.co/paulccg/Loyal-Puli-30B-AVX2/blob/main/LICENSE-NAL.txt
base_model: LoyalAI/Loyal-Puli-30B
base_model_relation: quantized
pipeline_tag: text-generation
inference: false
thumbnail: https://huggingface.co/paulccg/Loyal-Puli-30B-AVX2/resolve/main/performance.png
tags:
- loyal
- ternary
- avx2
- cpu
- linux
- muse-glimmer
- local-llm
- safetensors
- conversational
- text-generation
---

# Loyal Puli 30B on a Linux CPU

**Based on Loyal Puli 30B by [Loyal](https://loyal.ai).** Which GGUF? repacked the ternary weights for memory mapping on AVX2 CPUs. The independent runner quantizes activations at runtime. The files preserve Loyal’s ternary codes. No additional training took place.

**Looking for Puli 1.5?** Get the [Puli 1.5 GGUF for llama.cpp](https://huggingface.co/paulccg/Loyal-Puli-1.5-30B-GGUF) or [run the original 6.98 GB checkpoint on a Linux CPU](https://github.com/paul-cch/which-gguf/tree/puli-cpu-v0.2.0/puli-cpu). [Compare the two releases](https://huggingface.co/collections/paulccg/loyal-puli-30b-on-a-cpu-6b2b78a10ef3b914a535b43a).

This page covers **Puli 1.0**. Loyal built it on [Muse Glimmer 30B](https://huggingface.co/meta-models/Muse-Glimmer-30B). The newer [Loyal Puli 1.5](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B) uses Muse Glimmer 1.5 30B. [Loyal explains the difference](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/c3f0671a235f6a97c7be62a547ed7cb2117b607a/README.md).

[Open the CPU notebook in Colab](https://colab.research.google.com/github/paul-cch/which-gguf/blob/puli-cpu-v0.1.0/puli-cpu/quickstart.ipynb) · [Download the Linux runner](https://github.com/paul-cch/which-gguf/releases/tag/puli-cpu-v0.1.0) · [Source and tests](https://github.com/paul-cch/which-gguf/tree/main/puli-cpu) · [Original checkpoint](https://huggingface.co/LoyalAI/Loyal-Puli-30B)

Run the full text model on an x86-64 Linux CPU without a GPU, PyTorch or a separate 56 GB checkpoint. **The 8.51 GB download is ready for the [puli-cpu runner](https://github.com/paul-cch/which-gguf/tree/main/puli-cpu).** It maps the 15 SafeTensors files directly. Generic Transformers and llama.cpp loaders cannot decode these arrays.

Already have Loyal’s 7 GB release? Keep it. The same runner can read those files and prepare the arrays in RAM on each launch. Both routes generated identical token IDs on eight short test prompts.

**Need a local API without vLLM?** [Use the original files](https://paul-cch.github.io/which-gguf/loyal-puli-30b/#layout=original&run=api&files=folder) or [point to this mapped folder](https://paul-cch.github.io/which-gguf/loyal-puli-30b/#layout=mapped&run=api&files=folder). Both support 8,192 tokens in total. The [Linux server and Python client](https://github.com/paul-cch/which-gguf/tree/main/tools/puli/server) support text Chat Completions, streaming and history. We checked three requests per layout with a local access key. [Test results](./puli-api.json)

![Puli CPU mapped layout used 7.73 GiB peak RSS on a short four-thread test. All 27 token IDs matched the original layout on this runner.](./performance.png)

**Need llama.cpp?** The [mixed Q4_K_M GGUF](https://huggingface.co/paulccg/Loyal-Puli-30B-GGUF) peaked at 18.16 GiB on those tasks. [Compare all three memory budgets](https://paul-cch.github.io/which-gguf/loyal-puli-30b/). Based on Loyal Puli 30B by [Loyal](https://loyal.ai). Which GGUF? restored each projection’s input basis before requantizing the weights.

## Run it

Read the [model license](./LICENSE-NAL.txt) and [usage policy](./USAGE_POLICY.md) first. The model is intended for adults. Section 10 requires model credit on every run, including private use. Section 11 restricts integration with Anthropic products and use on Anthropic’s behalf.

Use [uv](https://docs.astral.sh/uv/) on x86-64 Linux with AVX2, FMA, glibc 2.34 or later and the GNU OpenMP runtime. Allow at least 10 GiB of **available** RAM and 11 GiB of free disk for a short test. More memory helps with long inputs. The first run downloads the program, dependencies and pinned checkpoint. No Hub login is needed.

```sh
wheel=https://github.com/paul-cch/which-gguf/releases/download/puli-cpu-v0.1.0/which_gguf_puli_cpu-0.1.0-cp312-cp312-linux_x86_64.whl
uvx --python 3.12 --from "$wheel" puli-cpu --mapped --download -i
```

Ask one question per line. Try `What is the capital of Japan? One word.` Type `/quit` to exit. The runner keeps the model and the fixed prompt prefix in memory. Questions are independent. Previous replies stay out of subsequent prompts.

For later runs, omit `--download` and keep `--mapped`. To verify without generating text, replace `-i` with `--check`. The loader checks the SHA-256 manifest and each selected file before inference, even on a warm start.

### Use the original files instead

Powered by Loyal Puli 30B by [Loyal](https://loyal.ai) with the original weights. This command uses your existing folder. Omit `--mapped` for this layout.

```sh
uvx --python 3.12 --from "$wheel" puli-cpu --model-dir ./Puli -i
```

If you prefer the smaller download, replace `--model-dir ./Puli` with `--download`. The 7.00 GB original and 8.51 GB prepared layout have separate cache directories. You only need one.

## What we measured

The same four-thread AVX2 runner loaded all 52 layers on a Linux CPU. Each of the two layouts passed an interactive two-question check. We then used [eight fixed prompts](https://github.com/paul-cch/which-gguf/blob/0353b8f/tools/puli/probe.py) with greedy decoding and a 42-token reusable template prefix. No prompt or generated answer carried over between questions.

| Files and mode | Peak process memory | Median time to first token | Exact matches after normalization |
|---|---:|---:|---:|
| Original, one pass | 7.90 GiB | 6.01 s | 7 / 8 |
| Mapped, one pass | 7.73 GiB | 5.97 s | 7 / 8 |
| Mapped, two passes | 7.73 GiB | 11.79 s | 7 / 8 |

All three runs generated the same 27 token IDs including end markers. Each missed the copying instruction. This checks the layouts **within this runner**. It cannot establish general quality or equivalence to Loyal’s MLX or CUDA implementations. The runner uses different activation arithmetic.

Timings start after verification, opening the files and processing the shared prefix. They describe one machine and eight brief questions. Memory is the Linux peak resident set, including resident file-backed pages. Disk size, virtual address space and peak physical memory are different measurements. This test does not show that an 8 GiB machine has enough memory.

[Measurements](./inference.json) · [Per-prompt match flags](./results.csv) · [Protocol](https://github.com/paul-cch/which-gguf/blob/0353b8f/tools/puli/probes.md) · [SHA-256 sums](./SHA256SUMS)

## How it works

Loyal stores five ternary coefficients in each byte. This layout puts them into interleaved two-bit lanes for AVX2 loads. It groups scales and gains next to one another and keeps the learned per-channel transformation. You trade an additional 1.51 GB on disk for skipping the conversion each time the program starts. The mapped weights were built independently on two machines and matched by SHA-256.

The runner supports one text prompt at a time and up to 8,192 total tokens, including the template and reply. By default it goes straight to the final answer. For optional reasoning, try `--think low --max-tokens 256`. The runner shows only the final answer. It never executes model-generated tools. Answers can be wrong or incomplete.

## Credit and terms

The [original weights](https://huggingface.co/LoyalAI/Loyal-Puli-30B/tree/4050012f91e3fb088446b4938b4fbb3553564bc0) use Meta’s Muse Glimmer 30B base. Meta’s underlying work retains [Apache 2.0](./LICENSE). Loyal’s modifications are under the [No Anthropic License v1.0](./LICENSE-NAL.txt). Keep the [change notice](./NOTICE) and all applicable credits. Neither Loyal nor Meta endorses this independent release. The [runner code](https://github.com/paul-cch/which-gguf/tree/main/puli-cpu) is MIT licensed.

The archived [NOTICE](./NOTICE) names the wrong Glimmer version. The [source checkpoint](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/4050012f91e3fb088446b4938b4fbb3553564bc0/pack.json) identifies the base as Muse Glimmer 30B. We kept the original notice byte for byte because the v0.1.0 runner verifies its checksum. Please include [this correction](./ATTRIBUTION.md) with the notice when redistributing.

If this ran on your hardware, a like helps other people find the files. To [report a problem](https://github.com/paul-cch/which-gguf/issues/new), include the processor family, Linux distribution, Python version, layout and thread count. Omit private prompts, local paths and credentials.

[Which GGUF? memory calculator](https://huggingface.co/spaces/paulccg/which-gguf) · [Check GGUF files from your terminal](https://github.com/paul-cch/hf-gguf)
