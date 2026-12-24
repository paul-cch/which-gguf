---
license: apache-2.0
base_model:
- LoyalAI/loyal-6gb
- ggml-org/Qwen3.8-27B-GGUF
base_model_relation: merge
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
- mtp
- speculative-decoding
- cpu
---

# Loyal 6GB with multi-token prediction for llama.cpp

Add multi-token prediction (MTP) to [Loyal AI’s 27B model](https://huggingface.co/LoyalAI/loyal-6gb) in a single **6.40 GB GGUF**. The predictor uses Loyal’s input and output weights. Sharing them saves **1.44 GB on disk** compared with installing the separate [ggml-org Q4_0 draft](https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF/blob/04022f64f79dd60cc01a1916a0021683f6bf5a06/mtp-Qwen3.8-27B-Q4_0.gguf).

[Download the GGUF](https://huggingface.co/paulccg/Loyal-6GB-MTP-GGUF/resolve/main/Loyal-6GB-TQ1_0-MTP.gguf?download=true) · [Add MTP to a local copy with a 239 MB download](https://paul-cch.github.io/which-gguf/loyal-6gb/#convert) · [Compare memory use](https://paul-cch.github.io/which-gguf/loyal-6gb/#mtp)

**Should you enable MTP?** On this Linux CPU, the built-in two-token draft made little difference to the median decode rate. Five prompts ran faster and five ran slower. The model accepted 705 of 1,058 suggestions. For a first chat we’d use the smaller [6.16 GB file](https://huggingface.co/paulccg/Loyal-6GB-TQ1_0-GGUF). [See each prompt](https://paul-cch.github.io/which-gguf/mtp-speed/) or [run the benchmark offline](https://github.com/paul-cch/which-gguf/releases/tag/mtp-speed-v1.0).

![Loyal 6GB with MTP. The combined GGUF needs 6.28 GiB of planned CPU buffers at 2K with an F16 cache.](./cover.png)

## Start a local chat

Use the [official llama.cpp b13638 release](https://github.com/ggml-org/llama.cpp/releases/tag/b13638). This example runs on CPU with thinking off, one slot and a two-token draft limit. The server listens on your machine at [127.0.0.1:8080](http://127.0.0.1:8080).

```sh
hf download paulccg/Loyal-6GB-MTP-GGUF Loyal-6GB-TQ1_0-MTP.gguf SHA256SUMS --local-dir .
sha256sum -c SHA256SUMS &&
llama-server -m Loyal-6GB-TQ1_0-MTP.gguf --host 127.0.0.1 --port 8080 \
  --offline --fit off --no-repack --no-mmproj -ngl 0 -ngld 0 -fa on \
  -t 4 -tb 4 -td 4 -tbd 4 -b 512 -ub 128 -c 2048 -ctk f16 -ctv f16 \
  -ctkd f16 -ctvd f16 --parallel 1 --no-cache-prompt --cache-ram 0 \
  --spec-type draft-mtp --spec-draft-n-max 2 \
  --reasoning off --chat-template-kwargs '{"enable_thinking":false}'
```

All weights are in the one file. Omit `--spec-type draft-mtp --spec-draft-n-max 2` to turn drafting off. Remove the final line and the preceding backslash to restore the model’s thinking defaults.

## Already have Loyal 6GB?

Use the [browser tool](https://paul-cch.github.io/which-gguf/loyal-6gb/#convert) in a desktop Chrome or Edge tab. Choose [Loyal’s original](https://huggingface.co/LoyalAI/loyal-6gb/tree/5a1e0aadca6e25468146e0ef18e1f191102de693) or the [stock TQ1_0 conversion](https://huggingface.co/paulccg/Loyal-6GB-TQ1_0-GGUF), then choose **Add MTP**. It reads a local file, fetches the last 239 MB of the draft and writes a new 6.40 GB file. Leave 7 GB free. Your model stays on your device.

For a terminal, extract the [converter](https://paul-cch.github.io/which-gguf/loyal-6gb/loyal-converter.zip) and run this from its folder with Node.js 22 or later. No npm dependencies are needed.

```sh
node add-mtp.mjs Loyal-6GB-TQ1_0.gguf Loyal-6GB-TQ1_0-MTP.gguf --download
```

To work offline replace `--download` with the path to `mtp-Qwen3.8-27B-Q4_0.gguf` from ggml-org. The converter checks every chunk it uses. [Output checksum](./SHA256SUMS)

## What does the prediction layer cost?

| Linux CPU, 2K context | Files on disk | Planned buffers | Peak RAM during two short prompts |
| --- | ---: | ---: | ---: |
| Plain Loyal TQ1_0 | 6.16 GB | 6.04 GiB | 6.24 GiB |
| Combined MTP | 6.40 GB | 6.28 GiB | 6.61 GiB |
| Plain Loyal + ggml-org draft | 7.84 GB | 7.61 GiB | 8.00 GiB |

The [192 allocation plans](./memory.csv) use llama-server b13638, CPU, one sequence, no repacking and a fixed F16 draft cache. The table uses an F16 target cache and at most two draft tokens. The [pilot](./pilot.json) used two CPU threads, greedy decoding and no warmup. Peak RAM is the server’s resident high-water mark. Leave extra memory for the OS, larger prompts and other programs.

All three runs returned the same token IDs for a sum and a counting prompt. With the combined file, the model accepted 22 of 23 proposed tokens. With the separate draft it accepted 22 of 22. The counting reply hit its 32-token cap. These easy prompts check the wiring. They tell us little about acceptance in a real conversation. We have no GPU, mobile or long-context test results.

## Does MTP speed up decoding?

We ran 100 timed requests with llama.cpp b13638 on a Linux x86-64 CPU. We used four threads, a 2K context, F16 cache and a single slot. The [protocol](https://github.com/paul-cch/which-gguf/blob/3d4397e4d9f8a825202224a250723c34917a3a21/tools/mtp/benchmark.md#fixed-loyal-protocol) fixed the two-token comparison before the run. Each of ten prompts ran twice per setting, up to 64 tokens per request. We used greedy decoding with thinking off. Each setting in each round had a new server and one warmup.

| Draft limit | Median decode ratio | Pooled tokens/s | Faster prompts | Accepted / proposed | Peak RAM |
|---|---:|---:|---:|---:|---:|
| Off | 1.0000 | 2.017 | — | — | 6.31 GiB |
| Built-in · 1 | 1.0196 | 2.008 | 6 / 10 | 539 / 693 | 6.62 GiB |
| Built-in · 2 | 0.9995 | 1.859 | 5 / 10 | 705 / 1,058 | 6.62 GiB |
| Built-in · 4 | 0.8660 | 1.502 | 4 / 10 | 813 / 1,666 | 6.64 GiB |
| Separate · 2 | 0.9750 | 1.838 | 4 / 10 | 705 / 1,054 | 8.01 GiB |

A ratio above 1 means faster. On the list of powers of two, decoding sped up by 17.9% with the built-in two-token draft. On the library notice it slowed by 23.3%. The generated tokens matched in both examples. At a limit of four the median decode rate fell 13.4%.

The two-token result depends on which prompts you include. Each draft setting reproduced 16 of 20 output token sequences exactly. The same two prompts changed on both repetitions, the night train story and the garden update. On the eight prompts with matching outputs, the two-token draft was 5.2% faster by the median decode ratio. That smaller group omits two slow prompts. We kept all ten for the primary comparison.

The median compares each prompt with drafting off. The pooled rate divides total decode steps by total decode time. The longest requests have more influence on that rate. Peak RAM is the highest resident memory we observed for a server in that setting. We did not measure CUDA, long prompts or answer quality.

[All 100 requests](./timings.csv) · [Settings and results](./results.json) · [Verify the numbers](https://github.com/paul-cch/which-gguf/blob/main/tools/mtp/benchmark.md#check-the-published-numbers)

## How the file was built

[Which GGUF?](https://huggingface.co/spaces/paulccg/which-gguf) applied [Mogra AI’s sign-folding idea](https://huggingface.co/mogra-ai/loyal-6gb-iphone) directly to TQ1_0 and kept the resulting 851 tensors unchanged. We added the 15 tensors of block 64 from ggml-org’s Qwen3.8-27B draft. The predictor uses Loyal’s Q2_K embeddings and Q3_K output matrix. It keeps its own [final normalization weights](https://github.com/ggml-org/llama.cpp/blob/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098/src/models/qwen35.cpp#L687-L702) in block 64. The separate draft has its own copies, so its proposals can differ. The tokenizer, chat template and all 20 architecture fields match the target. No additional quantization or training took place.

[All 866 tensor digests](./tensors.json) · [Byte comparisons](./verification.json) · [Code and protocol](https://github.com/paul-cch/which-gguf/tree/main/tools/loyal/mtp) · [Detailed change notice](./NOTICE)

The weights are derived from [Loyal AI](https://huggingface.co/LoyalAI/loyal-6gb), [ggml-org](https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF) and [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) under [Apache 2.0](./LICENSE). This is an independent release. The conversion scripts use the [MIT license](./SOURCE-LICENSE).
