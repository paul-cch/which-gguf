# How much memory does a GGUF use on a Mac?

[Compare Macs](https://paul-cch.github.io/which-gguf/mac/) · [Choose a file](https://paul-cch.github.io/which-gguf/#device=mac&memory=16&reserve=4&ctx=32768&kv=f16&repo=unsloth/Qwen3-14B-GGUF&quant=IQ4_XS) · [Download Parquet](../../data/apple_metal.parquet) · [Filter on the Hub](https://huggingface.co/datasets/paulccg/which-gguf/viewer/apple_metal/train)

**A smaller KV cache can bring a model within budget without changing the download.** On a 16 GiB Mac with 4 GiB kept free, the model has 12,288 MiB to work with. At 32K context these four files cross that line when you change both keys and values from F16 to Q8_0.

| Model | Publisher and file label | F16, MiB | Q8_0, MiB |
| --- | --- | ---: | ---: |
| Qwen3-14B | [unsloth · IQ4_XS](https://huggingface.co/unsloth/Qwen3-14B-GGUF) | 13,002 | 10,685 |
| DeepSeek-R1-Distill-Qwen-14B | [unsloth · Q4_K_M](https://huggingface.co/unsloth/DeepSeek-R1-Distill-Qwen-14B-GGUF) | 14,839 | 12,043 |
| Qwen2.5-Coder-14B-Instruct | [Qwen · Q4_0](https://huggingface.co/Qwen/Qwen2.5-Coder-14B-Instruct-GGUF) | 14,391 | 11,595 |
| Ministral-3-14B-Instruct-2512 | [unsloth · IQ4_XS](https://huggingface.co/unsloth/Ministral-3-14B-Instruct-2512-GGUF) | 12,320 | 10,008 |

The DeepSeek file leaves only 245 MiB on top of the reserve. Check what your other apps use before relying on such a narrow margin. A smaller cache can change the answers.

## What more unified memory buys you

The comparison counts each model name once if any indexed file meets the filters and fits. We took the smallest eligible allocation for each name, across publishers. At 32K, 110 of the 115 names have a plan with a file label of at least four bits. This filter uses the label. The tensors in a file can have different precisions.

| Unified memory, GiB | 8 | 16 | 24 | 32 | 48 | 64 | 96 | 128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Model names within budget at 32K, F16, 4 GiB free | 23 | 59 | 85 | 95 | 98 | 105 | 107 | 107 |

[Moving from 16 to 24 GiB](https://paul-cch.github.io/which-gguf/mac/#memory=16&compare=24&reserve=4&ctx=32768&kv=f16&bits=4&tab=change) adds 26 names, including Inkling 2 Mini and Muse Glimmer 1.5 30B. [Keeping 16 GiB and switching to Q8_0](https://paul-cch.github.io/which-gguf/mac/#memory=16&compare=24&reserve=4&ctx=32768&kv=f16&bits=4&tab=cache) adds four.

These are planned text buffers on an Apple M3. The survey uses the same machine for every budget. It does not measure throughput, physical peak memory, answer quality or whether you can load every file on your Mac. Allow room for macOS, the runtime and other apps. Add vision, speculative decoding or additional parallel chats separately.

## Check your own Mac

From the repository root, use Python 3.10+ and a recent llama.cpp build with `llama-fit-params` and `--log-jsonl`. The first command checks the published estimate. The second runs your own planner with the same file layout. Both commands work offline in a complete checkout.

```sh
python3 which_gguf.py unsloth/Qwen3-14B-GGUF --check --quant IQ4_XS \
  --device mac --memory 16 --reserve 4 --context 32k --kv q8_0 --offline
llama-fit-params --list-devices
python3 which_gguf_device.py unsloth/Qwen3-14B-GGUF --quant IQ4_XS \
  --device MTL0 --gpu-layers all --context 32k --kv q8_0 --offline
```

You can also download the [offline picker](https://github.com/paul-cch/which-gguf/releases/download/v1.8.0/which-gguf.pyz) or [device checker](https://github.com/paul-cch/which-gguf/releases/download/v1.8.0/which-gguf-device.pyz). Substitute the corresponding `.pyz` name for the Python script. Only the device checker needs llama.cpp.

## How we collected the plans

We used [the 23 December catalog](../../docs/catalog.json) and [sizing templates](../../data/gguf-templates.tar.xz) for 2,185 GGUF builds. The templates keep the metadata needed to size the model and the complete tensor directory. A temporary sparse file puts the expected space after each header. The [planner](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/common/fit.cpp#L70-L78) reads metadata only. Never use a sizing template for inference.

We grouped builds only when the ordered list of template hashes and payload lengths matched across all parts. We checked context support and picked the first repository and label in sorted order per group. This leaves 2,034 layouts across 33 architectures. We planned every supported combination of three cache formats (F16, Q8_0, Q4_0) and eight powers of two from 2K to 256K. The 42,966 distinct settings expand to 46,032 rows. `measured_as` identifies the representative. Equal sizing inputs say nothing about the values of the weights.

The standard plan runs `llama-fit-params --offline --fit-print on --log-jsonl` with `-ngl all -dev MTL0 -fa on -b 512 -ub 128 -t 2`, default repacking and matching `-ctk` and `-ctv` types. On Apple silicon, the Metal device and host share one memory pool.

* Each row has model, context, compute and overall (`self`) allocations. The planner truncates each to whole MiB separately. Use `upper_mib = metal_self_mib + host_self_mib + 2`. The two extra MiB cover the truncation of the two totals. They do not cover runtime overhead.
* For example, on [NemoChonk MXFP4](https://paul-cch.github.io/which-gguf/#repo=ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF&quant=MXFP4&device=mac&memory=64&reserve=4&ctx=32768&kv=q8_0), the planner reports 50,444 MiB on Metal and 844 MiB on the host. Adding 2 MiB gives 51,290 MiB, or 50.09 GiB.
* `plan_bytes` sums the six unrounded allocations. `chat_bytes` repeats the plan for one output. `plan_minus_chat_bytes` subtracts the latter from the former. Their difference comes from the compute buffers. The [compressed index](../../docs/apple-metal.json.gz) has the eight whole-MiB fields and both byte totals in its `columns` order. The Parquet table also contains each allocation in bytes.

We used the Homebrew build of [b13368](https://github.com/ggml-org/llama.cpp/tree/7b923e60af99239b876f33c192b736623ab573cf) for 2,177 builds. For the eight NemoChonk builds we used the macOS arm64 release of [b13638](https://github.com/ggml-org/llama.cpp/releases/tag/b13638). On [261 settings supported by both](../../data/apple-metal-controls.csv), all eight reported fields matched in 257 cases. Only the Metal compute and total fields differed in the other four, by at most 3 MiB. The Linux CPU plans use a different backend and revision. Comparing them cannot isolate the effect of Metal alone.

## Why one chat can need less memory

The [standard planner](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/tools/fit-params/fit-params.cpp#L28-L30) starts with [zero as the output limit](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/common/common.h#L491-L492). llama.cpp [uses the batch size](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/src/llama-context.cpp#L367-L369) and [limits outputs to the tokens in the graph](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/src/llama-context.cpp#L1021-L1027). With these settings the prompt graph can reserve space for 128 outputs.

[llama-server sets its own limit](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/tools/server/server-context.cpp#L1249-L1252). For [one text slot without a draft](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/common/speculative.cpp#L3349-L3360), it reserves one output. This controls how many positions need outputs in the same graph. It does not limit the length of the reply.

[outputs.cpp](outputs.cpp) changes only `n_outputs_max` between 0 and 1. It reads `common_memory_breakdown_rows` in bytes. We truncated each standard field independently and checked it against the official CLI for every measured setting.

Across the 42,966 distinct settings, reserving one output reduced planned memory every time. The median difference was 33.75 MiB. The largest saving was 185.69 MiB.

For example, [Muse Glimmer 1.5 30B UD-IQ2_M at 32K with F16](https://paul-cch.github.io/which-gguf/#repo=unsloth/Muse-Glimmer-1.5-30B-GGUF&quant=UD-IQ2_M&device=mac&memory=16&reserve=4&ctx=32768&kv=f16) has a standard plan of 12,338.6 MiB and a one-output plan of 12,269.2 MiB. Only the latter is below 12,288 MiB, with about 19 MiB to spare. The picker still uses the standard plan for its recommendation. Check the real server before counting on that margin.

## Check the server

We loaded one real file, [SmolLM2-135M-Instruct Q4_K_M](https://huggingface.co/unsloth/SmolLM2-135M-Instruct-GGUF/tree/9e6855bc4be717fca1ef21360a1db4b29d5c559a), on the same Mac with b13368. [Nine runs](loaded.json) covered 2K, 4K and 8K with each of the three caches. Each used a private Unix socket, one slot, a five-token prompt and eight generated tokens.

The reported weights and context matched in all nine cases. The standard plan’s two reported totals summed to 18–24 MiB more than the server’s. With one output, all four Metal fields matched the server. The host total remained 1–3 MiB higher. These comparisons use the printed whole-MiB values without the picker’s extra 2 MiB.

To repeat these loads, supply that exact 105,454,144-byte file. [loaded.py](loaded.py) verifies the file digest before launching the server.

```sh
python3 tools/metal/loaded.py /path/to/SmolLM2-135M-Instruct-Q4_K_M.gguf
```

## Reproduce the survey

To verify the published rows on any supported Unix machine, install `pyarrow` and run `python3 tools/metal/reference.py`. It reconstructs the table and browser index from the representative rows, checks the sizing inputs and verifies the repeated layouts. It does not rerun the Mac planner.

On a Mac, [reference.py](reference.py) can compare one layout with the published numbers. This step uses the installed CLI and needs no C++ build.

```sh
python3 tools/metal/reference.py --measure local.jsonl \
  --only unsloth/Qwen3-14B-GGUF:IQ4_XS
```

To include exact bytes, use headers and libraries from the same llama.cpp and ggml builds as your CLI. Set `LLAMA_SOURCE` to the matching llama.cpp checkout. This example uses the Homebrew library layout from our b13368 run.

```sh
llama="$(brew --prefix llama.cpp)"
ggml="$(brew --prefix ggml)"
clang++ -std=c++17 -O1 -fno-modules \
  -I"$LLAMA_SOURCE/common" -I"$llama/include" -I"$ggml/include" \
  -L"$llama/lib" -L"$ggml/lib" -Wl,-rpath,"$llama/lib" -Wl,-rpath,"$ggml/lib" \
  tools/metal/outputs.cpp -o outputs -lllama-common -lllama -lggml -lggml-base
python3 tools/metal/reference.py --measure paired.jsonl --outputs ./outputs \
  --only unsloth/Qwen3-14B-GGUF:IQ4_XS
```

For the full replay, run each measurement with its matching binary, headers and libraries. Pass `--binary PATH` to select a specific `llama-fit-params`. The `--build` option selects the corresponding subset of the reference data. It does not install or check the version for you. Use fresh output paths.

```sh
python3 tools/metal/reference.py --measure a.jsonl --build 13368 --outputs ./outputs-13368 --binary /path/to/b13368/llama-fit-params
python3 tools/metal/reference.py --measure b.jsonl --build 13638 --outputs ./outputs-13638 --binary /path/to/b13638/llama-fit-params
python3 tools/metal/reference.py --write a.jsonl b.jsonl --root replay
python3 tools/metal/reference.py --root replay
```

The scripts reject duplicate settings, missing rows, changes to model or context allocations between the two output limits, and disagreements between the standard byte counts and the CLI report. Other chips, compiler settings and llama.cpp versions can produce different plans.
