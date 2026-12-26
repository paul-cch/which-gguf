---
license: apache-2.0
base_model: LoyalAI/loyal-6gb
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
inference: false
tags:
- gguf
- llama-cpp
- loyal
- ternary
- tq1_0
- qwen3.8
- cpu
---

# Loyal 6GB for stock llama.cpp

Run [Loyal AI’s 27B model](https://huggingface.co/LoyalAI/loyal-6gb) with a standard llama.cpp release. The conversion keeps the original **6.16 GB** size, TQ1_0 packing, chat template and default thinking mode.

**[Download the GGUF](https://huggingface.co/paulccg/Loyal-6GB-TQ1_0-GGUF/resolve/v1.0/Loyal-6GB-TQ1_0.gguf?download=true)** · [Convert your existing file locally](https://paul-cch.github.io/which-gguf/loyal-6gb/#convert) · [Check RAM for your context](https://paul-cch.github.io/which-gguf/loyal-6gb/#run)

## Start a chat

Use a recent [llama.cpp release](https://github.com/ggml-org/llama.cpp/releases/tag/b13638). This command downloads the model once and runs it on the CPU.

```sh
llama-cli -hf paulccg/Loyal-6GB-TQ1_0-GGUF:TQ1_0 \
  --no-repack --fit off -ngl 0 -fa on -c 2048 -t 4 -tb 4 -b 512 -ub 128 \
  --temp 1 --top-p 0.95 --top-k 20 --min-p 0
```

Already have the converted file? Replace `-hf paulccg/Loyal-6GB-TQ1_0-GGUF:TQ1_0` with `-m Loyal-6GB-TQ1_0.gguf --offline`. To switch thinking off, add `--reasoning off --chat-template-kwargs '{"enable_thinking":false}'`. See [Loyal’s sampling notes](https://huggingface.co/LoyalAI/loyal-6gb#recommended-sampling-settings) for tool calls.

![Loyal 6GB on llama.cpp b13638. The file takes 5.74 GiB on disk. A short chat peaked at 6.30 GiB of process memory.](./cover.png)

## How much RAM does it take?

A [short, single-turn test](./inference.json) with thinking off returned the expected answer on the unmodified Linux x86-64 CPU build of llama.cpp b13638. The process peaked at **6.30 GiB** at 2K with an F16 cache. The planned buffer total was 6.13 GiB. Allow extra space for the runtime, operating system and other applications.

**Can you fit 128K on a 16 GiB computer?** If you leave 3 GiB free, the F16 plan at 14.04 GiB exceeds your budget. With Q8 for keys and values, the estimate falls to [10.29 GiB](https://paul-cch.github.io/which-gguf/quick/#repo=paulccg/Loyal-6GB-TQ1_0-GGUF&quant=TQ1_0&ctx=131072&memory=16&reserve=3&kv=q8_0&device=cpu&rev=308080e8ccc5fd73b5a3b66fd5a18c3f224a8080). That checks allocation only. We haven’t tested this file on a GPU or phone, or checked accuracy at long context.

[All 24 plans from 2K to 256K](./memory.csv) · [Calculator and converter source on GitHub](https://github.com/paul-cch/which-gguf)

**Want multi-token prediction?** The [combined 6.40 GB version](https://huggingface.co/paulccg/Loyal-6GB-MTP-GGUF) shares Loyal’s vocabulary weights with a Qwen3.8 prediction layer. You can [add it locally with a 239 MB download](https://paul-cch.github.io/which-gguf/loyal-6gb/#mtp). Start with this smaller model for ordinary chat.

## Already downloaded the original?

The [browser converter](https://paul-cch.github.io/which-gguf/loyal-6gb/#convert) creates a separate file locally. Choose a dedicated folder with 7 GB free in a desktop Chrome or Edge window. The converter checks each of 368 input and output chunks. You can also verify either GGUF without writing a file.

For an offline conversion, extract the [converter](https://paul-cch.github.io/which-gguf/loyal-6gb/loyal-converter.zip) and run this in the extracted folder with Node.js 22 or later. No npm dependencies are required.

```sh
node convert.mjs /path/to/loyal-6gb.gguf Loyal-6GB-TQ1_0.gguf
```

Use [this revision of Loyal’s original](https://huggingface.co/LoyalAI/loyal-6gb/tree/5a1e0aadca6e25468146e0ef18e1f191102de693). The converted output should match [SHA256SUMS](./SHA256SUMS).

## What changed?

Loyal’s patch flips signs on selected activations after a Hadamard transform. We applied those signs to the matching weight columns once, so stock llama.cpp can use its existing identity sign mode. [Mogra AI](https://huggingface.co/mogra-ai/loyal-6gb-iphone) described this approach for their TQ2_0 iPhone conversion. Our [converter](./fold.mjs) swaps ternary digits directly in TQ1_0. There was no training or further quantization.

We independently decoded the weights with GGML. All **24,326,963,200** transformed values matched the original times the intended sign. The 95,027,200 block scales and all 451 untouched tensors were byte-identical. This verifies the weights. Runtime rounding can still affect predictions.

## Does it make the same predictions?

**2,021 of 2,048 top choices agreed** with the original on eight WikiText-2 passages. The same converted file produced byte-identical captures of token IDs and next-token logits on the two CPU builds. Both files used F16 cache and the same preceding tokens for every prediction.

| Weights | llama.cpp | Top choices changed vs original | Correct | Perplexity |
| --- | --- | ---: | ---: | ---: |
| Original | Loyal patch | 0 | 1,028 | 10.59639 |
| Converted | Same patch | 27 | 1,030 | 10.59678 |
| Converted | Stock b13638 | 27 | 1,030 | 10.59678 |

The converted file’s mean forward KL divergence from the original was 0.0005363 nats per position. A different first choice can be right or wrong. Two more correct predictions here are too little evidence to infer an improvement. The test covers short English passages. It cannot tell us whether a generated conversation, tool call or GPU run will match.

[Per-window scores](./comparison.csv) · [Summary](./scores.json) · [Capture hashes](./captures.json) · [Study and attribution](https://github.com/paul-cch/which-gguf/tree/main/tools/loyal#measured-results)

[Verification counts](./verification.json) · [Source and comparison protocol](https://github.com/paul-cch/which-gguf/tree/f2c4f194f40ac966d1958daf3164d571e97fbb93/tools/loyal) · [Which GGUF?](https://huggingface.co/spaces/paulccg/which-gguf)

This independent conversion of Loyal 6GB is based on [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B). Both the source and converted weights retain the [Apache 2.0 license](./LICENSE). See [NOTICE](./NOTICE) for attribution and changes. The conversion scripts are [MIT licensed](./SOURCE-LICENSE).
