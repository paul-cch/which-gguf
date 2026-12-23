# Glimmer memory from 2K to 1M context

[Use the calculator](https://paul-cch.github.io/which-gguf/muse-glimmer/) · [7,080 buffer plans](../../data/glimmer-plans.csv) · [42 image settings](../../data/glimmer-vision.csv) · [Vision conversion](README.md)

At 256K context on llama.cpp b13638, Muse Glimmer 1.5 30B needs **3.34 GiB** for the F16 KV cache alone. Switching to Q8_0 keys with Q4_0 values saves **1.98 GiB** in the CPU plan. This comparison measures memory. It does not measure how the different caches affect answer quality.

| Keys | Values | KiB per additional token from 4K | 4K | 256K | 1M |
|---|---|---:|---:|---:|---:|
| F16 | F16 | 13.00 | 139.75 MiB | 3,415.75 MiB | 13,399.75 MiB |
| Q8_0 | Q8_0 | 6.91 | 78.30 MiB | 1,818.68 MiB | 7,122.68 MiB |
| Q8_0 | Q4_0 | 5.28 | 60.84 MiB | 1,391.71 MiB | 5,447.71 MiB |
| Q4_0 | Q4_0 | 3.66 | 43.37 MiB | 964.74 MiB | 3,772.74 MiB |

A K is 1,024 tokens and 1M is 1,048,576. The [question about memory per token](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/discussions/16) motivated these four cache choices. The long-context slopes agree with the calculation in that discussion. The buffer totals include extra space such as the sliding-window batch allowance.

## Why the first step is different

Each layer stores 2 heads of 128 values for K and 2 for V. Of 52 layers, 39 have a sliding window of 2,048 and 13 attend across the full sequence. With F16, each full layer adds 1 KiB per token. The 39 sliding layers together need 78 MiB at 2K. By 4K the CPU cache plan allots them 87.75 MiB. That is why the step from 2K to 4K takes 35.75 MiB. Each further 2K adds 26 MiB under these settings.

In the 256K plan with Meta INT4-Q4_K and a 256-token image cap, the text weights occupy 14.60 GiB. With F16 cache and the official INT4 vision file, the server plan is 19.65 GiB. Adding the INT4 draft increases it to 21.44 GiB. Keeping both vision and drafting while choosing Q8 keys and Q4 values brings it to 19.46 GiB. The [calculator](https://paul-cch.github.io/which-gguf/muse-glimmer/?model=meta-models%2FINT4-Q4_K&ctx=262144&kv=q8_0%2Fq4_0&vision=int4&cap=256&draft=1) lets you change one setting at a time.

## What was measured

[measure.py](measure.py) reads pinned GGUF metadata from [seven publishers](publishers.json) using bounded requests. It keeps all shards and identifies identical sets by their ordered SHA-256 digests. The ggml-org and AtomicChat Q8_0 files are byte-identical according to the Hub. We keep one row per distinct file set. The AtomicChat selection here covers the standard formats from the unmodified model repository.

[context.cpp](context.cpp) opens the sparse copies with `no_alloc` and `LLAMA_LOAD_MODE_NONE`. It calls `llama_get_memory_breakdown` for 59 file sets, four cache combinations, ten context lengths and three modes. The backend is Linux x86-64 CPU, Haswell, with Flash Attention, 512 batch, 128 microbatch, one sequence, two threads, repacking enabled and `swa_full=false`. Context length, batch and microbatch must match the request. These are plans at the requested sizes. No token generation or allocation of the full 1M cache is required.

1. `fit` uses the default output limits of `llama-fit-params`. It is the basis for the local hardware probe.
2. `server` follows [the server’s output limit calculation](https://github.com/ggml-org/llama.cpp/blob/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098/tools/server/server-context.cpp#L50) with one output position for one sequence.
3. `dflash2` uses four output positions and three rollback slots for three requested draft tokens. It loads [Meta’s INT4 DFlash-2](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/blob/916bf4e6737f6e99751310a7d4c569f21da516aa/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf) and creates a paired context with `ctx_other`, the same context length, F16 draft KV and no draft rollback slots. See the [draft context code](https://github.com/ggml-org/llama.cpp/blob/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098/common/speculative.cpp#L3214). This follows the buffer accounting in [common/fit.cpp](https://github.com/ggml-org/llama.cpp/blob/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098/common/fit.cpp#L309). It excludes additional state created when executing a draft algorithm. It does not test acceptance rates, speed or compatibility during generation.

All memory columns are bytes. `model` includes `repacked`. `context` is the target cache allocation. `compute` is working space. The three `draft_` allocations use the same definitions. Where `shared` is 1, both CPU contexts allow sharing, so count the larger compute buffer once. Add the target and draft weights and context allocations. This gives `total`. [export.py](export.py) verifies the totals and checks that every build has the same context and compute allocations before sharing the curves in the browser.

[vision.py](vision.py) measures six vision files with `mtmd_get_memory_usage` at the default cap and six explicit caps. Add the selected projector’s `total` once. Image tokens consume space in the selected window. This estimates a single image. A plan above the budget or an image limit at least as large as the entire window does not qualify as a fit. The estimate leaves out OS overhead, other applications, process state, web UI, tokenizer, extra buffers and prompt caching. Keep a margin.

## Try your actual GPU backend

Download [which-gguf-glimmer.pyz](https://github.com/paul-cch/which-gguf/releases/download/glimmer-v1.0/which-gguf-glimmer.pyz) (189 KiB) and install [llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/b13638). Run with Python 3.10+ and a sparse temporary filesystem. Put `llama-fit-params` on your PATH. All templates are included. The command creates temporary files with the tensor dimensions, placeholder vocabulary and no model weights.

```sh
python3 which-gguf-glimmer.pyz meta-models/Muse-Glimmer-1.5-30B-GGUF \
  --quant INT4-Q4_K --offline --context 256K --kv q8_0/q4_0 --gpu-layers 0,26,40,all --json
```

Paste the JSON into [the matching setup](https://paul-cch.github.io/which-gguf/muse-glimmer/?kv=q8_0%2Fq4_0#device) to view host and device totals. Keep the two budgets separate for a discrete GPU. This checks only the text model, cache and compute buffers. The probe leaves out file paths and hardware names. The page makes no requests with the pasted data.

We checked all 40 Meta text settings and the 256K mixed-cache setting for the other 59 publisher entries including the mirror against the original header plans. All 99 runs matched the official Linux CPU tool’s whole-MiB columns, including CPU_REPACK. We also exercised the four-way split on software Vulkan. No physical GPU or CUDA test was performed. b13638 can exit before the logging thread emits the detailed JSON event. The probe repeats only successful offline plans that have a plain Host row but no event. It rejects incomplete reports because the plain row can omit repacked weights.

## Reproduce the tables and zipapp

Use the [conversion build setup](README.md#reproduce-the-conversion) through the two build scripts, with the official b13638 binaries, `WORKDIR` and Python dependencies. Use a fresh directory for each change of backend or revision. The measurement tool caches completed settings by the file digests. The two local projectors should be at `$WORKDIR/glimmer/glimmer-{compact,wide}.gguf`. The other models only need GGUF headers.

```sh
export PATH="$LLAMA_LIB_DIR:$PATH"
python3 tools/glimmer/measure.py
python3 tools/glimmer/vision.py
python3 tools/glimmer/bundle.py
python3 tools/glimmer/export.py
python3 tools/glimmer/tables.py
node --test tests/glimmer.test.js
```

The commands use Linux `prlimit` to bound processing of external metadata. The archive digest is pinned to the original compressor and template build. The [public measurements](https://huggingface.co/datasets/paulccg/which-gguf) include the publisher, revision and file hashes.
