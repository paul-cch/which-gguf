---
title: Nemotron Dory 2.0 GGUF · Loop and RAM calculator
emoji: 🧮
colorFrom: green
colorTo: blue
sdk: static
app_file: index.html
license: mit
short_description: Compare cache settings and copy the llama.cpp CPU commands
thumbnail: https://huggingface.co/spaces/paulccg/nemotron-dory2-gguf/resolve/main/cover.png
tags:
  - nvidia
  - nemotron
  - dory2
  - llama-cpp
  - gguf
  - kv-cache
  - local-llm
  - offline
models:
  - paulccg/Nemotron-Dory2.0-4B-Last-Loop-GGUF
  - nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF
  - HollowRose/Dory2.0-4B-GGUF
  - Jpluethe/NVIDIA-Nemotron-Labs-Dory2.0-4B-Snapdragon-X2-GGUF
  - Me-Daniel/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF
  - Xylolabs/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF
  - maternion/Nemotron-Labs-Dory2.0-4B-GGUF
  - netprojects/Nemotron-Labs-Dory2.0-4B-GGUF
  - niruai/Dory2.0-4B-GGUF
  - roman220220/Dory2.0-4B-GGUF-jang-imatrix
  - superbolt-labs/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16-GGUF
---

# How much RAM do four Dory loops need?

With [maternion’s Q4_K_M](https://huggingface.co/maternion/Nemotron-Labs-Dory2.0-4B-GGUF/tree/0a514db9d094235f673cca9886a91377b44d1288), four loops and an F16 cache, a 128K context takes **10.40 GiB** of planned CPU buffers. Tell llama.cpp to keep only the last loop’s keys and values and the plan drops to **5.90 GiB**. Both use the same 2.76 GB GGUF. The change can affect answers.

[Start with two loops at 4K](https://paul-cch.github.io/which-gguf/nemotron-dory-2/?ctx=4096&loops=2&mode=per_loop) · [Try four loops at 128K](https://paul-cch.github.io/which-gguf/nemotron-dory-2/) · [Get the Linux CPU kit](https://github.com/paul-cch/which-gguf/releases/tag/dory-v1.1) · [Save the offline calculator](https://huggingface.co/spaces/paulccg/nemotron-dory2-gguf/resolve/main/index.html?download=true)

**[Try the 2.49 GB Last Loop GGUF](https://huggingface.co/paulccg/Nemotron-Dory2.0-4B-Last-Loop-GGUF)**. This conversion uses four loops and caches the last one by default. At 4K we measured 2.62 GiB of CPU buffers with F16 keys and values. [Open this plan](https://paul-cch.github.io/which-gguf/nemotron-dory-2/?file=paulccg%2FLastLoop-Q4_K_M&ctx=4096&loops=4&mode=last_loop&kv=f16&ram=8&reserve=2) or [check the six short-text results](https://huggingface.co/paulccg/Nemotron-Dory2.0-4B-Last-Loop-GGUF#short-text-test).

## Already running Dory?

Replace your loop settings with this argument to try the smaller cache at four loops. To restore a separate cache for each loop, change `last_loop` to `per_loop`.

```sh
--override-kv 'dory2.num_loops=int:4,dory2.recurrent_kv_cache_mode=str:last_loop'
```

At 256K, Dory needs 15 sets of F16 keys and values with a cache for every loop. Each set takes 1 GiB. Storing only the last loop leaves six sets and **saves 9 GiB**. The recurrent layers still need separate state on every pass.

| Context | Per loop | Last loop | Saving |
|---:|---:|---:|---:|
| 4K | 3.01 GiB | 2.87 GiB | 144 MiB |
| 32K | 4.68 GiB | 3.56 GiB | 1.125 GiB |
| 128K | 10.40 GiB | 5.90 GiB | 4.5 GiB |
| 256K | 18.02 GiB | 9.02 GiB | 9 GiB |

The totals include all planned buffers for one CPU chat slot with the same Q4_K_M file and F16 cache. Leave room for your OS and runtime. Peak RAM can be higher.

## Which file should I get?

Compare 57 listings from eleven publishers. Seven groups have matching SHA-256 checksums. For example, NVIDIA, HollowRose and maternion list the same BF16 file. You only need one copy.

If you already have a GGUF, choose **Identify my file**. Your browser matches the file size and reads up to 8 MiB of header data locally. It uploads nothing. Run the full SHA-256 check in step 2 before loading weights.

## Does Dory preserve tool arguments?

The 57 listings share a chat template that writes `True`, `False` and `None` for JSON booleans and null in saved calls. The llama.cpp text parser recovered 16 of 22 calls exactly. A [one-line override](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/discussions/2) preserved 21. The string `"null"` still changed to JSON null in a field that accepts both.

[Check your file](https://paul-cch.github.io/which-gguf/tool-calls/#model=dory&case=null) to save a separate template and copy the server flags. We checked the rendered text with the Linux kit. We haven’t tested Dory’s generated tool calls.

## What did you test?

We used [the llama.cpp revision recommended by NVIDIA](https://github.com/shan18/llama.cpp/tree/c7a2009584dce855eb7dece379010e89f1ceb521). We checked 192 combinations for each of the 49 distinct files using the GGUF headers. The calculator also provides the separate `llama-fit-params` estimate. Its batch compute buffer can be larger than the one the chat server reserves.

On a Linux CPU, we loaded the complete maternion Q4_K_M at 4K and tested six combinations. The server reported exactly the planned bytes for weights, context and compute. All six answered one arithmetic question correctly. For the first case, we collected memory and the answer in two separate runs. We haven’t tested a full 256K conversation, speed, GPU offload or long-context quality.

[Six CPU checks](./cpu-checks.json) · [Download all 10,944 rows](https://huggingface.co/spaces/paulccg/nemotron-dory2-gguf/resolve/main/dory-plans.csv?download=true) · [Reproduce the measurements](https://github.com/paul-cch/which-gguf/tree/main/tools/dory) · [NVIDIA’s model guide](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) · [Plan another model](https://huggingface.co/spaces/paulccg/which-gguf)
