# Can an 8 GiB GPU run Inkling 2 Mini?

[Compare both budgets across 614 builds](https://paul-cch.github.io/which-gguf/moe/) · [Compare the seven plans](https://paul-cch.github.io/which-gguf/device/#inkling) or [download the viewer and command-line helper](https://github.com/paul-cch/which-gguf/releases/tag/moe-v0.1.0).

The [UD-IQ4_XS file](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/blob/8078d149286eec7193795413b9e0643da6d11fa1/Inkling-2-Mini-UD-IQ4_XS.gguf) is 15.73 GB. With the routed experts in system RAM, an 8 GiB GPU has room on paper. At 32K context with F16 keys and values, requesting 4 GiB for the expert cache gave **6,158 MiB on the device and 14,415 MiB on the host**. The table below uses whole MiB from the CLI. The exact margin is 1,009.48 MiB at 4 GiB and the shortfall is 5.23 MiB at 5 GiB. Enabling the expert cache also adds 12 KiB on the host.

We used llama.cpp [b13638](https://github.com/ggml-org/llama.cpp/releases/tag/b13638) with Mesa software Vulkan on Linux x86-64. The planner read GGUF metadata. We did not load the weights, run inference or measure a physical GPU. Leave room for other applications, the driver and the runtime in both memory pools. Backends can place different tensors on the CPU.

In a separate CPU experiment, we loaded this exact file and recorded which experts it selected. [Replay the story](https://paul-cch.github.io/which-gguf/moe/replay/#trace=inkling-map) and [the Python snippet](https://paul-cch.github.io/which-gguf/moe/replay/#trace=inkling-tides). With a 4 GiB cache, Inkling’s CPU route gave an estimated 43.11 GiB of expert uploads on 256 story tokens and 60.15 GiB on 256 tokens of Python. [How the replay handles shared layers and scales](replay/).

| Requested expert cache | Device MiB | System RAM MiB | Margin with 7 GiB available |
| ---: | ---: | ---: | ---: |
| 0 GiB | 2,067 | 14,415 | 5,101 MiB left |
| 1 GiB | 3,077 | 14,415 | 4,091 MiB left |
| 2 GiB | 4,106 | 14,415 | 3,062 MiB left |
| 3 GiB | 5,129 | 14,415 | 2,039 MiB left |
| 4 GiB | 6,158 | 14,415 | 1,010 MiB left |
| 5 GiB | 7,173 | 14,415 | 5 MiB over |
| 6 GiB | 8,201 | 14,415 | 1,033 MiB over |

All seven rows keep the routed weights on the host. A zero request disables the expert cache. It still leaves the expert weights in system RAM. The GPU cache holds extra copies of frequently used experts. Its allocation appears in the **context** column alongside the KV cache. The two caches serve different purposes.

A request of 4,096 MiB raised the device total by 4,091 MiB. The planner allocates whole slots and some groups may have too few slots to cache. Check the change from zero on your hardware. Larger caches do not guarantee faster generation.

## Check your GPU without downloading the model

Install `llama-fit-params` from a compatible llama.cpp build with your GPU backend. Download [which-gguf-device.pyz](https://github.com/paul-cch/which-gguf/releases/download/moe-v0.1.0/which-gguf-device.pyz) and run it with Python 3.10 or later. This file includes the sizing templates.

```sh
python3 which-gguf-device.pyz unsloth/Inkling-2-Mini-GGUF \
  --quant UD-IQ4_XS --context 32k --kv f16 --gpu-layers all \
  --moe-cache-mib 0,1024,2048,3072,4096,5120,6144 --offline --json
```

Paste the JSON into [Read a log](https://paul-cch.github.io/which-gguf/device/) to inspect both budgets. Omit `--json` for a terminal table. Use `--device CUDA0` or another name from `llama-fit-params --list-devices` to restrict the plan to one device. The helper uses sparse temporary files. They have the same tensor geometry as the indexed file and contain no usable weights.

If you have the GGUF, the underlying check for the 4 GiB request is

```sh
llama-fit-params -m ./Inkling-2-Mini-UD-IQ4_XS.gguf \
  --offline --fit-print on --log-jsonl -ngl all --cpu-moe --no-repack \
  --moe-cache-mib 4096 -c 32768 -fa on -ctk f16 -ctv f16 -b 512 -ub 128 -t 2
```

The reference run selected `-dev Vulkan0`. We disabled repacking in every row because the cache cannot read back repacked CPU weights in b13638. The `-ngl all` flag requests GPU placement for the other layers, subject to backend support. The [automatic `--moe-cache-fit` option](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/docs/moe-cache.md) makes decisions at load time. These plans compare fixed requests.

## Check the evidence

1. [Seven F16 plans](../../data/inkling-moe.json) contain the MiB rows from the CLI. llama.cpp rounds each field and total down independently. A row’s displayed parts can add up to less than its total.
2. [Twelve comparisons](../../data/inkling-moe-check.json) cover F16, Q8_0 and Q4_0 at 32K with 0, 1,024, 4,096 and 5,120 MiB requested. The sizing template and a sparse file built from the original 11,980,000-byte header gave identical plans. Each `bytes` array lists model, context and compute allocations for the device followed by the host. The `cli` array is the same order in MiB. Both totals and all six components agreed with `llama-fit-params`.
3. [The inventory](../../data/moe-builds.csv) has 614 builds across 46 repositories with tensors matching [llama.cpp’s expert pattern](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/common/common.h#L1339). Inkling UD-IQ4_XS has 88 matching tensors, 14,035,472,384 bytes in 24 physical blocks. The model reuses blocks. Counting all 48 logical layers as separate copies would overstate the weights. This inventory tells you which files have expert tensors. It cannot establish that a specific backend can cache them.

From the repository root, with the b13638 planner on your path, run

```sh
python3 tools/moe/check_inkling.py --fetch-header --device Vulkan0 --reference
```

The command asks for only the pinned header, checks its length and SHA-256, then compares both inputs with the CLI. Substitute `--file /path/to/Inkling-2-Mini-UD-IQ4_XS.gguf` for `--fetch-header` to stay offline. Omit `--reference` to compare the inputs on a different backend without requiring the exact software Vulkan totals. To rebuild the inventory, install PyArrow and run `python3 tools/moe/inventory.py`.
