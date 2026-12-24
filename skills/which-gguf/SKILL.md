---
name: which-gguf
description: Choose a llama.cpp GGUF file for a memory budget, split a mixture-of-experts model across RAM and VRAM, find the longest context for a chat or perplexity run, compare KV cache settings, check multi-token prediction (MTP) and draft files, or include a vision projector before downloading weights.
---

# Which GGUF?

Use the user's target device and context. If the target is this computer and hardware inspection is in scope, use read-only system information. Check for container limits. Distinguish total memory from what is free right now. Use one pool of CPU RAM, Mac unified memory or GPU VRAM. Adding pools together will give a misleading answer.

## Query

Use the installed `which-gguf` command, or run the tagged CLI with [uv](https://docs.astral.sh/uv/). In the offline bundle, use `python3 scripts/which_gguf.py --offline` from the skill folder. The online CLI downloads a checksum-verified public index on first use. The query stays local.

```sh
uvx --from git+https://github.com/paul-cch/which-gguf.git@v1.8.0 which-gguf Qwen3.5 --memory 16 --reserve 3 --context 32k --pinned --limit 4 --json
```

Set `--device cpu`, `--device mac` or `--device gpu`. Values for memory and reserve are in 0.25 GiB steps. A 16 GiB device with 3 GiB kept free leaves 13 GiB for inference buffers. Adjust the reserve for current usage. Context windows double from 2K through 256K. For an intermediate length, check the next larger window and state the rounding.

For one exact publisher and label, use `--check`. This also returns an over-budget result with the shortfall, available cache alternatives and the longest sampled context that fits.

```sh
which-gguf unsloth/Qwen3-4B-Instruct-2507-GGUF --check --quant Q4_K_M --memory 16 --reserve 3 --context 128k --kv f16 --pinned --json
```

## Check Apple silicon

Add `--device mac` to a text query. Give the total unified memory and a reserve in GiB. Keep the CPU and GPU in a single pool. The first run outside an offline bundle downloads an additional public index.

```sh
which-gguf ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF --quant MXFP4 --check --device mac --memory 64 --reserve 4 --context 32k --kv q8_0 --json
```

Report the reference chip and `llama_build` with the result. `total_bytes` includes both `metal_bytes` and `host_bytes` plus 2 MiB to cover truncated totals. Summing the individual model, context and compute fields instead also requires `rounding_bytes`. Use just one method. `plan_bytes` and `chat_bytes` give the unrounded standard and single-output totals. A chat estimate inside the budget can still fail, so keep the main `status` and report a close result. These are Apple M3 planner results. Check the user’s actual backend if it matters. A plan cannot establish speed, peak memory or model support on a different Mac.

## Split a mixture-of-experts model across CPU and GPU

Use `which-gguf-moe` for a single discrete GPU. Supply **two available amounts** in GiB after allowing for the OS, other apps and the runtime. In the offline bundle run `python3 scripts/which_gguf_moe.py` with the same arguments plus `--offline`.

```sh
which-gguf-moe unsloth/Inkling-2-Mini-GGUF:UD-IQ4_XS --vram 7 --ram 20 -c 32k --kv f16 --json
```

Report the selected expert cache request, both allocations and both margins. The routed weights stay on the host. A GPU expert cache adds copies. `auto` picks the largest tested request within both budgets that raised device use without a warning, or zero when that fits. `selected` may show the over-budget baseline. A null result means the setting has no plan. Only suggest flags when `flags` is present. This table uses software Vulkan. It estimates allocations for text at 2K through 64K. Verify with the target backend before a download. It cannot predict speed.

## Find the longest context

For one text file on CPU, use `which-gguf-context`. In the offline bundle run `python3 scripts/which_gguf_context.py` with the same arguments plus `--offline`. Supply `OWNER/REPO:QUANT` or the public link to any part of an indexed GGUF.

```sh
which-gguf-context unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-IQ3_XXS -m 16 --reserve 3 --kv q8_0:q4_0 --json
```

By default this checks one chat session. Use `--mode batch` for one chunk with llama-perplexity b13638. The scorer also needs memory for a batch of outputs and the scores it copies. Omit `--kv` to compare all supported cache pairs. Keys come first. Add `--context 6321` to check a request that rounds up to 6,400.

Read each row of `results` separately. Report `fits`, `context_tokens`, `spare_bytes` and `max_tokens`. A null maximum means that no tested length fits. If `noncontiguous_fit` is true, check any shorter length explicitly. If the maximum equals `grid_max_tokens`, longer windows may be untested. The limit covers input and output together. It estimates CPU buffer use and says nothing about long-context accuracy. These commands expect the local GGUF parts in the working directory.

## Check multi-token prediction

Use `--mtp` for one text-only CPU slot. Specify the exact repository and quantization. Compare all same-revision draft choices with `--all`, or select a specific one by exact path or digest with `--draft-file`. Set `--draft-max` to 1, 2, 4 or 8. Two is the default.

```sh
which-gguf ggml-org/gemma-4-E2B-it-GGUF --check --quant Q4_0 -m 8 --reserve 3 -c 32K --mtp --all --json
```

Report whether the prediction block is built in or uses a separate draft. Use `mtp_delta_bytes` relative to `mtp_off_bytes` in the same row. The regular text planner has different buffer settings. An empty result only rules out a matching plan in this snapshot. For a local file use the [inspector](https://paul-cch.github.io/which-gguf/inspect.html). For throughput point to the [paired CPU test](https://github.com/paul-cch/which-gguf/blob/main/tools/mtp/benchmark.md).

## Include images

Use `--vision` for text plus a companion image encoder on CPU. Add `--all` to compare matching files. The optional `--image-max-tokens` accepts 256, 512, 1024 or 2048 where supported. Match the exact `projector` path or SHA-256 with `--projector`. The total and download size already include the encoder. `vision_delta_bytes` includes changes to text buffers. Image tokens consume the same context as the prompt and answer. A lower image budget can lose detail.

```sh
which-gguf unsloth/Qwen4-35B-A3B-GGUF --check --quant UD-Q3_K_XL --memory 32 --reserve 2 --context 32k --vision --all --json
```

## Check an installed backend

If the user wants a device-specific check and has a recent local `llama-fit-params` with `--log-jsonl`, use the device command. The first run downloads public sizing templates. An [offline Python bundle](https://github.com/paul-cch/which-gguf/releases/download/v1.8.0/which-gguf-device.pyz) is available separately. It requires sparse temporary files. Neither route downloads the actual weights.

```sh
uvx --from git+https://github.com/paul-cch/which-gguf.git@v1.8.0 which-gguf-device unsloth/Qwen3.5-9B-GGUF --quant Q4_K_M --context 32k --kv f16 --gpu-layers 0,8,16,all --json
```

Within each setting, use the `self` MiB total for each row. Count `CPU_REPACK` alongside Host for RAM. Compare each discrete GPU with its own VRAM budget. For unified memory, add the reported CPU and device allocations and flag possible shared mappings. Separate different layer settings. Treat unrecognized extra buffers as unresolved. Keep names and logs private. [View the rows locally](https://paul-cch.github.io/which-gguf/device/).

## Interpret

- Check `repo`, `quant`, `revision` and every entry in `files`. Use `total_bytes`, `spare_bytes` and `status` for the fit decision. `file_bytes` covers disk space. Divide bytes by 2³⁰ for GiB. Keep CPU estimates separate from peak process memory. GPU mode compares CPU buffers against VRAM. Mac mode checks Metal and host buffers together.
- Use `total_bytes_by_cache` to compare the same weights across cache settings. Recheck a proposed alternative with `--kv q8_0` or `--kv q4_0` before returning its command. Compressed caches can affect quality and require backend support.
- An empty `--check` result means that exact plan is missing. Point to the [browser inspector](https://paulccg-which-gguf.static.hf.space/inspect.html) for a public link or a local file. Keep private model names, paths and credentials out of public URLs.
- Include the returned setup `url` and the remaining margin. Label a margin below 0.5 GiB as tight. The ordering reflects availability and memory use, without benchmarking response quality or speed.
- The suggested `command` downloads model weights and runs inference. Give it to the user when useful. Execute it only when their request covers that download and run.
