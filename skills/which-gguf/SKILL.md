---
name: which-gguf
description: Choose a llama.cpp GGUF file for a memory budget, check whether a specific build fits at a given context length, or compare KV cache settings before downloading weights.
---

# Which GGUF?

Use the user's target device and context. If the target is this computer and hardware inspection is in scope, use read-only system information. Check for container limits. Distinguish total memory from what is free right now. Use one pool of CPU RAM, Mac unified memory or GPU VRAM. Adding pools together will give a misleading answer.

## Query

Use the installed `which-gguf` command, or run the tagged CLI with [uv](https://docs.astral.sh/uv/). In the offline bundle, use `python3 scripts/which_gguf.py --offline` from the skill folder. The online CLI downloads a checksum-verified public index on first use. The query stays local.

```sh
uvx --from git+https://github.com/paul-cch/which-gguf.git@v1.2.0 which-gguf Qwen3.5 --memory 16 --reserve 3 --context 32k --pinned --limit 4 --json
```

Set `--device cpu`, `--device mac` or `--device gpu`. Values for memory and reserve are in 0.25 GiB steps. A 16 GiB device with 3 GiB kept free leaves 13 GiB for inference buffers. Adjust the reserve for current usage. Context windows double from 2K through 256K. For an intermediate length, check the next larger window and state the rounding.

For one exact publisher and label, use `--check`. This also returns an over-budget result with the shortfall, available cache alternatives and the longest sampled context that fits.

```sh
which-gguf unsloth/Qwen3-4B-Instruct-2507-GGUF --check --quant Q4_K_M --memory 16 --reserve 3 --context 128k --kv f16 --pinned --json
```

## Interpret

- Check `repo`, `quant`, `revision` and every entry in `files`. Use `total_bytes`, `spare_bytes` and `status` for the fit decision. `file_bytes` covers disk space. Divide bytes by 2³⁰ for GiB. Keep CPU estimates separate from peak process memory. GPU and Mac modes approximate with CPU buffers.
- Use `total_bytes_by_cache` to compare the same weights across cache settings. Recheck a proposed alternative with `--kv q8_0` or `--kv q4_0` before returning its command. Compressed caches can affect quality and require backend support.
- An empty `--check` result means that exact plan is missing. Point to the [browser inspector](https://paulccg-which-gguf.static.hf.space/inspect.html) for a public link or a local file. Keep private model names, paths and credentials out of public URLs.
- Include the returned setup `url` and the remaining margin. Label a margin below 0.5 GiB as tight. The ordering reflects availability and memory use, without benchmarking response quality or speed.
- The suggested `command` downloads model weights and runs inference. Give it to the user when useful. Execute it only when their request covers that download and run.
