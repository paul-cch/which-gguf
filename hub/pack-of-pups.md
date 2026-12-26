---
license: apache-2.0
base_model: LoyalAI/Pack-of-Pups
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
inference: false
thumbnail: https://huggingface.co/paulccg/Pack-of-Pups-IQ2_XS-GGUF/resolve/main/cover.png
tags:
- gguf
- llama-cpp
- qwen4
- mixture-of-experts
- quantization
- local-llm
- tool-calling
---

# Pack of Pups · 16 GB for llama.cpp

[Pack of Pups by Loyal AI](https://huggingface.co/LoyalAI/Pack-of-Pups) runs on an unmodified Linux CPU build of llama.cpp. This independent conversion comes in three GGUF files totalling **16.00 GB**. Download all three, then point llama.cpp at the first one.

The server peaked at **11.48 GiB** on six short requests at 2K context. It passed all six checks, including two function calls. A 16 GiB computer may still run short of memory on longer chats. The 4.17 GiB lookup table loads a page at a time, and the OS decides how much stays in RAM.

[Check your RAM and context length](https://paul-cch.github.io/which-gguf/pack-of-pups/) · [Files and hashes](./manifest.json) · [Conversion code](https://github.com/paul-cch/which-gguf/tree/main/tools/pups)

![Six short CPU requests at 2K context. IQ2_XS Mix peaked at 11.48 GiB and Q2_K at 13.63 GiB.](./cover.png)

## Run on a Linux CPU

Use the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) and [llama.cpp b13638](https://github.com/ggml-org/llama.cpp/releases/tag/b13638). This starts a text-only server on [localhost](http://127.0.0.1:8080/) with the settings used for the chat checks. Leave extra disk space for temporary files.

```sh
dir="./pups-IQ2_XS-Mix"
hf download paulccg/Pack-of-Pups-IQ2_XS-GGUF \
  --revision 1ad9ab984343120aec086302d5ae6a05422b69ea \
  --include 'Pack-of-Pups-IQ2_XS-Mix-*.gguf' --include 'SHA256SUMS' \
  --local-dir "$dir" &&
(cd "$dir" && sha256sum --check SHA256SUMS) &&
llama-server -m "$dir/Pack-of-Pups-IQ2_XS-Mix-00001-of-00003.gguf" \
  --host 127.0.0.1 --port 8080 --offline --fit off --parallel 1 \
  -ngl 0 -t 4 -tb 4 -fa on -b 512 -ub 128 -c 2048 -ctk f16 -ctv f16 \
  --no-repack --no-warmup --no-cache-prompt --cache-ram 0 \
  --reasoning off --chat-template-kwargs '{"enable_thinking":false}'
```

If you already downloaded the files, run only the checksum and server commands with `dir` set to your folder. Keep all three parts together with their original names.

## What fits in RAM?

These CPU allocation estimates count every lookup row. They exclude the OS, other applications and runtime overhead. The measured peak above covers only the server process during six short requests.

| F16 cache | Other buffers | Whole lookup table | Full plan |
| --- | ---: | ---: | ---: |
| 2K | 10.86 GiB | 4.17 GiB | 15.03 GiB |
| 8K | 11.00 GiB | 4.17 GiB | 15.18 GiB |
| 32K | 11.59 GiB | 4.17 GiB | 15.77 GiB |
| 128K | 14.01 GiB | 4.17 GiB | 18.18 GiB |

At 8K on a 16 GiB machine with 2 GiB set aside, you can fit about 3 GiB of the 4.17 GiB lookup table alongside the other buffers. Repeated reads from a slow drive can stall generation. Figures are rounded separately.

**Would a smaller cache close that gap?** With Q4 for both keys and values, [the full 8K plan still needs 15.04 GiB](https://paul-cch.github.io/which-gguf/quick/#repo=paulccg/Pack-of-Pups-IQ2_XS-GGUF&quant=IQ2_XS-Mix&ctx=8192&memory=16&reserve=2&kv=q4_0&device=cpu&rev=ab9b95d4f4dea77ce902165a8088246d6373b5dd). That saves about 0.14 GiB and leaves the lookup table unchanged. [See the calculator and converter on GitHub](https://github.com/paul-cch/which-gguf).

[All 144 CPU plans](./server-memory.csv) · [Compare cache formats at 32K](https://paul-cch.github.io/which-gguf/pack-of-pups/#ram=16&reserve=2&ctx=32&k=q8_0&v=q4_0&variant=iq2_mix)

## What changes compared with Q2_K?

We compared this release with [Hugme06’s Q2_K](https://huggingface.co/Hugme06/Pack-of-Pups-GGUF/tree/364d0f8aa8e71092dfddc8c2fe13369fb9beda31). The smaller download saves 2.64 GB. It assigned slightly more probability to the actual next tokens on average, but its first choice matched the text 11 fewer times.

| Test | IQ2_XS Mix | Q2_K |
| --- | ---: | ---: |
| Download | 16.00 GB | 18.64 GB |
| Peak server RAM in the chat checks | 11.48 GiB | 13.63 GiB |
| Chat checks passed | 6 / 6 | 6 / 6 |
| Perplexity on the same 4,096 predictions | 10.62 | 10.78 |
| Passages with lower loss | 9 / 16 | 7 / 16 |
| Correct first choices | 2,068 | 2,079 |

We scored 256 next tokens in each of 16 WikiText-2 passages, always giving both models the same preceding text. The perplexity ratio was **0.9852** overall and ranged from 0.854 to 1.089 by passage. The first choice changed on 957 of 4,096 predictions. Mean KL divergence was 0.3015 nats from Q2_K to IQ2_XS Mix and 0.3042 in the other direction.

We checked arithmetic, copying, French, JSON and two function calls. No function ran. Both builds use quantized weights and their conversion methods differ. These results cannot isolate the effect of one quantizer or predict general chat quality. We haven’t tested GPUs, phones, long-context generation, vision or MTP.

[Test plan published before inference](https://github.com/paul-cch/which-gguf/blob/98a25aec8479bafbc0ddf460f8d57c0d6c1fa9dc/tools/pups/evaluation.md) · [Summary](./results.json) · [Each passage](./predictions.csv) · [Chat checks](./chat.json)

## What’s in the three files?

1. The tokenizer, metadata and shared weights occupy 1.87 GB. These weights use F32, Q4_K, Q5_K, Q6_K and Q8_0.
2. The routed experts occupy 9.65 GB. Gate and up projections use IQ2_XS. Down projections use IQ2_S.
3. The 4.48 GB lookup table uses PTQ1_0. We reversed this part and reproduced the SHA-256 hashes of all 128 original lookup files. The expert and shared weight conversions lose precision.

Loyal’s model has a 35B mixture of experts based on Qwen4-35B-A3B and another 20.48 billion lookup entries. llama.cpp counts 55,518,065,792 values in total. The [audit](./audit.json) covers all lookup rows and samples of the other weights.

## Credits and license

Original model by [Loyal AI](https://huggingface.co/LoyalAI/Pack-of-Pups/tree/0fd0bfd5114e9bb85a1423a2908c6eac22ccdc66), based on Qwen4-35B-A3B by Alibaba Cloud. Copyright 2026 Alibaba Cloud. The [Apache License 2.0](./LICENSE) applies. See the [change notice](./NOTICE) for conversion details.

The [manifest](./manifest.json) credits the Qwen4 importance matrices from Unsloth and bartowski. WikiText-2 comes from Wikipedia contributors via Merity et al. See the [dataset credits](https://github.com/paul-cch/which-gguf/blob/main/tools/cache_study/README.md#data-credit). The reports contain aggregate measurements, hashes and check outcomes.
