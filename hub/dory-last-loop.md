---
license: other
license_name: openmdw-1.1
license_link: https://openmdw.ai/license/1-1/
base_model: nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
inference: false
language:
- en
tags:
- gguf
- llama-cpp
- dory2
- nemotron-labs
- kv-cache
- quantization
- local-llm
---

# Nemotron Labs Dory 2.0 4B · Last Loop Q4_K mix

A **2.49 GB** GGUF of [NVIDIA’s Dory 2.0](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16). The model runs four loops by default and keeps the last pass through the repeating attention layers in its KV cache. At a 128K window the CPU plan is **5.65 GiB**. A separate cache for each pass takes **10.15 GiB** with the same weights. Changing this setting can change the answers.

**Already have Dory?** Try `--override-kv 'dory2.num_loops=int:4,dory2.recurrent_kv_cache_mode=str:last_loop'` on your current file first. The cache savings come from that setting. This download also changes the quantization.

[Compare files and settings](https://huggingface.co/spaces/paulccg/nemotron-dory2-gguf) · [Get the Linux CPU kit](https://github.com/paul-cch/which-gguf/releases/tag/dory-v1.0) · [Build from source](https://github.com/paul-cch/which-gguf/tree/main/tools/dory/last_loop)

## Run it on a Linux CPU

Use [the llama.cpp fork NVIDIA recommends](https://github.com/shan18/llama.cpp/tree/c7a2009584dce855eb7dece379010e89f1ceb521) for the `dory2` architecture. We tested the model on Linux x86-64. The prebuilt kit requires SSE4.2, AVX, AVX2, BMI2, F16C, FMA and [compatible system libraries](https://github.com/paul-cch/which-gguf/blob/main/tools/dory/linux.md). For other CPUs, see the [native build](https://github.com/paul-cch/which-gguf/tree/main/tools/dory#reproduce-the-grid). We haven’t tested GPU inference.

In a new directory, download the GGUF and the kit. Both have pinned SHA-256 digests.

```bash
set -eu
file=Nemotron-Dory2.0-4B-LastLoop-Q4_K_M.gguf
curl -fL "https://huggingface.co/paulccg/Nemotron-Dory2.0-4B-Last-Loop-GGUF/resolve/v1.0/$file" -o "$file"
echo "e9533e79a3727f673c7e452b5b863fcf1f883fcb2d72fec8023ce05534cb8d29  $file" | sha256sum --check -
curl -fL https://github.com/paul-cch/which-gguf/releases/download/dory-v1.0/dory-cpu-x86_64.tar.gz -o dory-cpu-x86_64.tar.gz
echo '9a78fd606291a6f2231f6665da06f7490baa2f3b6a87a7da5916798688a7d636  dory-cpu-x86_64.tar.gz' | sha256sum --check -
tar -xzf dory-cpu-x86_64.tar.gz
(cd llama.cpp-dory && sha256sum --check SHA256SUMS)
```

Start the server in the same shell. It listens only on this computer, without authentication. Stop it with Ctrl+C. Run the server directly because the kit’s `chat.sh` selects two loops with separate caches.

```bash
./llama.cpp-dory/build/bin/llama-server -m "$file" \
  --host 127.0.0.1 --port 8080 --alias dory --offline --no-webui \
  --no-repack --load-mode mmap --fit off --no-context-shift \
  -ngl 0 -fa on -t 2 -tb 2 -c 4096 -b 512 -ub 512 \
  --parallel 1 --cache-ram 0 -ctk f16 -ctv f16 --jinja --reasoning off
```

In another terminal, try a prompt.

```bash
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"dory","messages":[{"role":"user","content":"What is 17 + 25? Reply with just the number."}],"temperature":0,"max_tokens":12,"seed":42,"stream":false,"cache_prompt":false}'
```

## Using tools

In saved tool calls, this GGUF’s template writes `True`, `False` and `None` for JSON booleans and null. On 22 synthetic calls the text parser recovered 16 exactly. With [mr-andrey-isachenko’s proposed change](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/discussions/2), it recovered 21. The literal string `"null"` still became JSON null when the field allowed both types.

[Open the tool call checker](https://paul-cch.github.io/which-gguf/tool-calls/#model=last&case=null), choose this GGUF and save the separate `.jinja` file. Add `--chat-template-file ./tool-history-82753bef5c.jinja` after `--jinja` in the command above and restart the server. Remove that option to switch back. The weights stay unchanged.

We verified the rendered calls with this file’s header and the Linux server kit. This tests formatting and parsing. [Only the separate Qwen3.5 test](https://paul-cch.github.io/which-gguf/tool-calls/#evidence) measured model responses.

## How much RAM?

These are GiB of CPU buffers for one chat slot, including weights, context and compute. Reserve room for the rest of the process, your OS and other programs. A 6 GiB plan does not guarantee a fit on a 6 GiB machine.

| Window | Separate caches, F16 | Last loop, F16 | Last loop, Q8_0 |
|---:|---:|---:|---:|
| 4K | 2.76 | 2.62 | 2.58 |
| 32K | 4.43 | 3.30 | 2.95 |
| 64K | 6.34 | 4.09 | 3.38 |
| 128K | 10.15 | 5.65 | 4.24 |
| 256K | 17.77 | 8.77 | 5.96 |

For Q8_0 use `-ctk q8_0 -ctv q8_0`. To keep a separate cache for each loop add `--override-kv 'dory2.recurrent_kv_cache_mode=str:per_loop'`. [All 192 plans](./plans.csv) include a second compute estimate for the sizing CLI, which reserves more outputs than a single chat slot.

At 4K we [loaded the complete model](./chat.json) with F16 and Q8_0 caches. Both runs used four loops and the file’s last-loop default. The server allocations matched all three planned buffers in each run. Both answered the arithmetic prompt with `42` and chose the cheapest of three colors correctly. The [prebuilt CPU kit](https://github.com/paul-cch/which-gguf/blob/main/data/dory-last-loop/kit-chat.json) matched all four answers, token counts and buffer sizes from our native build. These are short generation checks. We did not fill a 256K window or test recall at that length.

## Short-text test

We compared perplexity on the same 510 next-token predictions from WikiText-2. Lower is better on this passage. The two files have identical tokenizer fields. We used four loops for every run.

| Four loops | F16, per loop | F16, last loop | Q8_0, last loop | F16 last / per loop |
|---|---:|---:|---:|---:|
| Last Loop, 2.49 GB | 10.3592 | 10.3144 | 10.3327 | 0.9957 |
| [maternion Q4_K_M](https://huggingface.co/maternion/Nemotron-Labs-Dory2.0-4B-GGUF/tree/0a514db9d094235f673cca9886a91377b44d1288), 2.76 GB | 10.2039 | 10.2389 | 10.2317 | 1.0034 |

Switching to the last-loop cache with F16 lowered perplexity by 0.43% on the 2.49 GB file and raised it by 0.34% on the 2.76 GB file. The larger file scored better at all three settings. Two short chunks of English text cannot tell us whether either file can recall details from a long conversation.

[Six measurements and checksums](./perplexity.json) · [Test procedure](https://github.com/paul-cch/which-gguf/blob/main/tools/dory/last_loop/perplexity.md)

## What changed in the weights?

We converted [NVIDIA’s BF16 GGUF](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF/tree/a08b6fd522cfca5b2a5d63cb075073da944125c9) directly, keeping the tokenizer, template and all 306 F32 tensors. Of 468 BF16 matrices, 152 became Q4_K, 35 became Q5_K and 281 became Q8_0. This is a custom Q4_K_M mix.

We averaged normalized input statistics from [roman220220](https://huggingface.co/roman220220/Dory2.0-4B-GGUF-jang-imatrix) and [NetProjects](https://huggingface.co/netprojects/Nemotron-Labs-Dory2.0-4B-GGUF). We used [SuperBolt Labs’ three-loop statistics](https://huggingface.co/superbolt-labs/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16-GGUF) only to measure reconstruction error. The audit checked 774 tensor hashes and 12,382 sampled decoded rows. Relative L2 error against BF16 was 7.05% across the 468 matrices. This measures weight reconstruction. The test above measures next-token prediction.

[Input digests](./imatrices.json) · [Conversion](./conversion.json) · [Tensor journal](./tensors.jsonl) · [Readback audit](./audit.json) · [File checksum](./SHA256SUMS)

## License and credits

Original model by NVIDIA Corporation. Independent conversion by paulccg for [Which GGUF?](https://huggingface.co/spaces/paulccg/which-gguf). See [OpenMDW 1.1](./LICENSE), [source credits and changes](./NOTICE) and [NetProjects’ notice](./notices/NetProjects.txt). NVIDIA’s original notes cover [bias](./nvidia/bias.md), [explainability](./nvidia/explainability.md), [privacy](./nvidia/privacy.md) and [safety](./nvidia/safety.md). This conversion has no endorsement from NVIDIA or the calibration publishers.
