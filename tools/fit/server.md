# Why did my server print a different memory total?

The weights and context matched in four small checks. The compute buffers differed. With one ordinary text slot, llama-server planned for one output. The memory planner used the batch limit.

We started [llama.cpp b13638](https://github.com/ggml-org/llama.cpp/tree/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4) with [Unsloth’s SmolLM2 135M Instruct Q4_K_M](https://huggingface.co/unsloth/SmolLM2-135M-Instruct-GGUF/blob/9e6855bc4be717fca1ef21360a1db4b29d5c559a/SmolLM2-135M-Instruct-Q4_K_M.gguf). Each server completed a five-token prompt with eight generated tokens on Linux x86-64. The Vulkan runs used Mesa software rendering.

| Backend | Context | Keys / values | GPU layers | Planned RAM | Server RAM | Planned device | Server device |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 8,192 | F16 / F16 | 0 | 305 | 283 | — | — |
| CPU | 4,096 | Q8_0 / Q4_0 | 0 | 162 | 140 | — | — |
| Vulkan | 4,096 | F16 / F16 | 6 | 163 | 164 | 80 | 62 |
| Vulkan | 8,192 | Q8_0 / Q4_0 | 16 | 103 | 104 | 125 | 107 |

Values are **MiB from the reported allocation rows**. RAM includes the separate 7 MiB CPU repacking row where present. We did not measure process peaks, physical VRAM use or throughput. These differences are specific to this build, model and settings. Do not subtract them from other estimates.

## What changes?

For a plain text server with one slot and no draft tokens, [the server](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/tools/server/server-context.cpp#L50-L73) [sets the two output limits](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/tools/server/server-context.cpp#L1334-L1336) to [one](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/common/speculative.cpp#L3367-L3377). With both limits at zero, [the context uses the batch size](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/src/llama-context.cpp#L382-L384), here 512. These limits affect the work a single evaluation can request. The server can still generate longer replies.

[The control](outputs.cpp) runs the same layout twice, changing only `n_outputs_max` and `n_outputs_max_per_seq` from 0 to 1. Without allocating weights, zero reproduced all four planner reports. One reproduced both CPU server reports, with up to 1 MiB per row still different on Vulkan. With weights loaded and both limits set to one, every reported row matched the corresponding server report after rounding. [Inspect the byte counts and startup flags](../../data/fit-servers.json).

## Try a local check

Use the [device tool](README.md#pick-a-split) with a trusted local file. Run the server separately. Set `model` to the path to your copy.

```sh
model=./SmolLM2-135M-Instruct-Q4_K_M.gguf
python3 -I which-gguf-device.pyz --file "$model" --offline --device none --ram 1 -c 8192
llama-server -m "$model" --offline --no-mmproj --fit off -dev none -ngl 0 -c 8192 -np 1 -ctk f16 -ctv f16 -fa on -b 512 -ub 128 -t 2 --log-jsonl
```

We used a temporary Unix socket for each run, disabled the web UI, issued [one local completion](../metal/loaded.py) and stopped the server before reading its memory event. In the example above, send a request locally and stop the process with Ctrl+C. [Open the viewer](https://paul-cch.github.io/which-gguf/device/) to read the memory table or `fit_memory_breakdown` event. The viewer keeps the report in your tab.

For the control, use a checkout of the linked llama.cpp revision and matching shared libraries. On Linux, set `src` and `lib` to their directories. From this folder, run the following.

```sh
g++ -std=c++17 -O2 -I"$src/include" -I"$src/ggml/include" -I"$src/common" outputs.cpp -L"$lib" -Wl,-rpath-link,"$lib" -lllama-common -lllama -lggml -lggml-base -o outputs
LD_LIBRARY_PATH="$lib" ./outputs "$lib" "$model" none 0 8192 f16 f16 1
LD_LIBRARY_PATH="$lib" ./outputs "$lib" "$model" none 0 8192 f16 f16 1 --load
```

The last argument before `--load` enables CPU repacking. To check the second Vulkan example use `Vulkan0 16 8192 q8_0 q4_0 1` and the Vulkan libraries. Only use `--load` when you have enough memory for the weights and context. [Recheck all four saved reports without the model](README.md#check-the-evidence).
