---
license: other
license_name: no-anthropic-license-v1.0
license_link: https://huggingface.co/paulccg/Loyal-Puli-1.5-30B-GGUF/blob/main/LICENSE-NAL.txt
base_model: LoyalAI/Loyal-Puli-1.5-30B
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
inference: false
thumbnail: https://huggingface.co/paulccg/Loyal-Puli-1.5-30B-GGUF/resolve/main/cover.png
tags:
- gguf
- llama-cpp
- muse-glimmer
- loyal
- cpu
- local-llm
- conversational
---

# Loyal Puli 1.5 30B GGUF for llama.cpp

**Based on Loyal Puli 1.5 by [Loyal](https://loyal.ai).** Which GGUF? restored the packed projections and quantized them to mixed Q4_K_M. This independent conversion runs the 52-layer text model in stock llama.cpp.

**There are two files called `Loyal-Puli-1.5-30B-Q4_K_M.gguf`.** This one is **19.25 GB**. [Loyal’s release](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B-GGUF) is **16.94 GB**. Keep this one in `Puli-GGUF` and Loyal’s in `Loyal-GGUF`. [Check which file you have](https://paul-cch.github.io/which-gguf/loyal-puli-1-5/) using its size and first 64 KiB, then verify the full checksum.

At 2K with F16 cache, llama.cpp plans **18.13 GiB** for this conversion and **15.97 GiB** for [Loyal’s Q4](https://paul-cch.github.io/which-gguf/loyal-puli-1-5/#layout=Q4_K_M&ram=24&reserve=3&ctx=2048&kv=f16). Leave extra room for the runtime and OS. Of the two Q4 files, I tested answers only on this 19.25 GB conversion.

**Using a GPU?** [Compare both Q4_K_M files at 32K](https://paul-cch.github.io/which-gguf/loyal-puli-1-5/split/#model=which-15). With 11 GiB of usable VRAM, 13 GiB of usable RAM and an F16 cache, our software Vulkan test allowed `-ngl 36` for this file and `-ngl 39` for Loyal’s. [Test your backend](https://paul-cch.github.io/which-gguf/loyal-puli-1-5/split/#local) with the [96 KB checker](https://github.com/paul-cch/which-gguf/releases/download/puli-split-v1.0.0/puli-fit.pyz). It uses the GGUF shapes, so you can skip the weight download. These are allocation estimates. We haven’t measured GPU speed for either GGUF.

**Need a smaller file?** [Loyal’s 7.60 GB TQ1_G](https://paul-cch.github.io/which-gguf/loyal-puli-1-5/#layout=TQ1_G&ctx=4096) needs a patched llama.cpp. The [9.8 MB Linux CPU kit](https://github.com/paul-cch/which-gguf/tree/puli-tq1g-v1.0.0/tools/puli/ternary) includes the patch, chat and a local API. The 2K F16 plan is **7.22 GiB**. With a 4K slot, the server peaked at **7.55 GiB** on eight short questions, a streamed repeat and a 2,048-token lookup. A short answer took 104 seconds at the median on four CPU threads. [Checks and timings](https://paul-cch.github.io/which-gguf/loyal-puli-1-5/#tested-tq). Powered by Loyal Puli 1.5 by [Loyal](https://loyal.ai).

[Check your RAM and copy a command](https://paul-cch.github.io/which-gguf/loyal-puli-1-5/#layout=gguf&ram=24&reserve=3&ctx=2048&kv=f16) · [Identify a local Puli file](https://paul-cch.github.io/which-gguf/loyal-puli-1-5/)

**Already have [Loyal’s original](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B)?** On Linux with AVX2 and FMA, you can [use the 6.98 GB download directly](https://github.com/paul-cch/which-gguf/tree/puli-cpu-v0.3.1/puli-cpu) or [open the CPU notebook](https://colab.research.google.com/github/paul-cch/which-gguf/blob/puli-cpu-v0.3.1/puli-cpu/quickstart-1.5.ipynb). Use `--compact` to read those files in place. The 0.3.1 runner accepts both the first release and the Mac update. Under a 2,100 MiB limit, [two short answers](https://github.com/paul-cch/which-gguf/blob/puli-cpu-v0.3.1/data/puli-1.5-compact-v0.3.1.json) took 598.9 seconds including setup. Both matched. With `--think low`, [a separate 512-token input](https://github.com/paul-cch/which-gguf/tree/puli-cpu-v0.3.1/tools/puli#short-retrieval-test) used all 96 allowed output tokens and returned none of the three requested codes.

**Want a local API?** Choose the [original folder](https://paul-cch.github.io/which-gguf/loyal-puli-1-5/#layout=packed&run=api&files=folder) or [this GGUF](https://paul-cch.github.io/which-gguf/loyal-puli-1-5/#layout=gguf&run=api&files=folder&ram=24&reserve=3). The [Linux CPU server](https://github.com/paul-cch/which-gguf/tree/puli-api-v0.2.0/tools/puli/server) accepts text Chat Completions on `127.0.0.1`. We tested a direct request, streaming and a follow-up with history on each layout. [Results](https://github.com/paul-cch/which-gguf/blob/puli-api-v0.2.0/data/puli-api-v0.2.0.json)

## Run the GGUF on a CPU

Read the [license](./LICENSE-NAL.txt) and [usage policy](./USAGE_POLICY.md) first. Use the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) and put [llama-cli b13638](https://github.com/ggml-org/llama.cpp/releases/tag/b13638) on your path.

```sh
hf download paulccg/Loyal-Puli-1.5-30B-GGUF Loyal-Puli-1.5-30B-Q4_K_M.gguf run.sh SHA256SUMS \
  --revision v1.0 --local-dir Puli-GGUF &&
cd Puli-GGUF && sha256sum -c SHA256SUMS && bash run.sh
```

[The launcher](./run.sh) prints the required credit, selects the CPU and uses four threads, a 2,048-token context and low `reasoning_effort`. Use `bash run.sh` for later sessions. Set `PULI_GGUF` if you move the file. The [first Puli model](https://huggingface.co/paulccg/Loyal-Puli-30B-GGUF) uses a different chat template.

![The CPU runner uses the original 6.98 GB download. The llama.cpp GGUF is 19.25 GB.](./cover.png)

**Prefer to build locally?** The [converter’s `--source-dir` option](https://github.com/paul-cch/which-gguf/tree/puli-cpu-v0.3.1/tools/puli#reuse-a-local-checkpoint) reuses the packed files. Keep them separate from the build directory and allow room for the 19.25 GB output.

## What I checked

1. **Eight short prompts.** In [one CPU batch](./inference-batch.json) with llama.cpp b13638, all eight answers ended within 16 tokens. Seven matched the targets. The model missed a request to copy `K7Q9`. I used greedy decoding, two threads, a shared prefix and direct answers. The test did not evaluate long conversations, tool use or reasoning quality.
2. **Template and tokenizer.** On the finished GGUF, [llama-server and the reference template](./template-check.json) produced the same token IDs for all eight inputs. A [separate check](./cross-check.json) matched 93 token IDs on six multilingual and code examples.
3. **Weights.** I checked all [731 tensors](./verification.json), then reconstructed 198 selected rows in 18 matrices independently. The 156 Q4_K feed-forward matrices had 7.41% relative weight RMSE against the restored BF16 rows. The other 262 matrices used Q8_0 and had 0.55% relative weight RMSE. The 313 normalization vectors use F32. These errors describe the weights. They cannot predict answer accuracy.

Loyal stores up to five ternary weights per byte. To use standard llama.cpp operations, the [converter](https://github.com/paul-cch/which-gguf/tree/puli-cpu-v0.3.1/tools/puli) reverses the input rotation, restores the learned scales and quantizes the matrices again. This adds error and explains the larger download. Loyal’s published benchmark scores apply to the original model.

## Choosing a context

| Context | Planned CPU buffers with F16 cache |
|---:|---:|
| 2,048 | 18.13 GiB |
| 8,192 | 18.21 GiB |
| 32,768 | 18.53 GiB |
| 131,072 | 19.77 GiB |

With 19 GiB available for buffers, [Q8 at 128K](https://paul-cch.github.io/which-gguf/quick/#repo=paulccg/Loyal-Puli-1.5-30B-GGUF&quant=Q4_K_M&ctx=131072&memory=24&reserve=5&kv=q8_0&device=cpu&rev=f2b26e53eb5d8d234c829cac2c63bbad91a7cbd0) leaves just 0.03 GiB to spare. I’d start at 64K, where Q8 needs 18.52 GiB. You can change the reserve and compare all three cache formats for this 19.25 GB file.

[All 24 plans](./memory.csv) cover F16, Q8_0 and Q4_0 caches with one sequence, Flash Attention, 512 batch tokens and a 128-token microbatch. The figures exclude other process memory. [Loyal advertises 131K](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B), while the [configuration](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/blob/a3a0fa4d2e87904e685058327d790f532a07efcf/config.json) specifies 1,048,576 positions. The 256K entries only show what the allocator reserved. I tested this GGUF with short prompts at 2K on a Linux CPU. I haven’t tested it on GPU or Mac.

### Can Puli handle 500K or 1M tokens?

**Use [Loyal’s original packed checkpoint](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/tree/0a1513241ed08e53fcc3e6695f7bb0b69249c4a4) for this experiment.** On one A100, it returned three codes in the right order from a synthetic list at 2,048, 130,560, 500,000 and 1,000,000 input tokens. I used the same three codes once at each length. I’d stay within the advertised 131,072 positions for everyday use.

| Input tokens | Time including model load | Peak PyTorch allocation |
| ---: | ---: | ---: |
| 500,000 | 7 min 36 s | 14.582 GB |
| 1,000,000 | 19 min 7 s | 21.242 GB |

I used Loyal’s CUDA runner with `--strength low --prefill 2048 --max-tokens 512`. The driver and other processes need extra memory. [See the prompts, measurements and scorer](https://paul-cch.github.io/which-gguf/recall/) or [try fresh codes](https://paul-cch.github.io/which-gguf/recall/#try). These measurements apply only to the packed CUDA runner. [Check the limits for each file](https://paul-cch.github.io/which-gguf/loyal-puli-1-5/#long).

[Set a reply cap](https://paul-cch.github.io/which-gguf/loyal-puli-1-5/#cuda) even on short prompts. For a 157-token input, `--max-tokens 512` brings full-attention KV storage down from 13 GiB to 8.49 MiB in Loyal’s `chat.py`. [Test the CUDA setup](https://github.com/paul-cch/which-gguf/tree/three-codes-v1.0.0/tools/puli/cuda) before loading weights.

## File and license

The [GGUF](./Loyal-Puli-1.5-30B-Q4_K_M.gguf) contains 19,246,222,336 bytes. Its [SHA-256](./SHA256SUMS) is `e2facde3d545aa7b9bd8fb0ffd5a12373305f22f6480f3cb7f8b26c5d4f8d189`.

The [original checkpoint](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/tree/a3a0fa4d2e87904e685058327d790f532a07efcf) is powered by Loyal Puli 1.5 by [Loyal](https://loyal.ai). Meta’s Muse Glimmer 1.5 30B base retains [Apache 2.0](./LICENSE). Loyal’s modifications use the [No Anthropic License v1.0](./LICENSE-NAL.txt). Keep the [notice](./NOTICE), licenses and model credit. Section 10 requires attribution, including on private runs. Section 11 restricts integration with Anthropic products and use of the weights and outputs. The model is for adults. Neither Loyal nor Meta endorses this conversion.

If the conversion helped, like this model on the Hub or [star Which GGUF?](https://github.com/paul-cch/which-gguf) to find the scripts and memory guides again.
