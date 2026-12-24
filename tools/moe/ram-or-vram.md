# Would another 4 GiB help more in RAM or VRAM?

On a PC with **7 GiB of VRAM and 13 GiB of system RAM free**, another 4 GiB of system RAM let **83 more builds** fit. Extra VRAM left the count unchanged, but gave **117 of the 163** that already fit room for a larger expert cache.

[Try your own budgets](https://paul-cch.github.io/which-gguf/moe/ram-or-vram/) · [Download all 614 rows](../../docs/moe/ram-or-vram/example.csv) · [Check the plan on your GPU](README.md#check-your-gpu-first)

[![Adding 4 GiB of RAM changed the number of builds within budget from 163 to 246. With another 4 GiB of VRAM, the count stayed at 163.](../../docs/moe/ram-or-vram/preview.png)](https://paul-cch.github.io/which-gguf/moe/ram-or-vram/)

These figures assume an 8 GiB graphics card and a 16 GiB PC with 1 GiB and 3 GiB already in use. Enter what you have free after leaving room for the driver, operating system, runtime and other applications. The two increases are equal in capacity. They can differ in cost.

## Why the GPU can have room to spare

We kept the routed expert weights on the CPU. llama.cpp can cache copies on the GPU so it can reuse them. The original weights still need space in system memory.

Of the 614 builds, 269 downloads were at most 20 GiB. Even with the expert cache off, 106 of those exceeded the available 13 GiB of RAM. Every one of those 106 stayed within 7 GiB of VRAM.

| Unsloth GGUF | Download | GPU cache request | Planned VRAM | Planned RAM |
| --- | ---: | ---: | ---: | ---: |
| [Inkling 2 Mini UD-IQ4_XS](https://paul-cch.github.io/which-gguf/moe/#repo=unsloth/Inkling-2-Mini-GGUF&quant=UD-IQ4_XS&ctx=32768&kv=f16&vram=7&ram=13&cache=0) | 15.73 GB | Off | 2.02 GiB | 14.08 GiB |
| [Inkling with extra system RAM](https://paul-cch.github.io/which-gguf/moe/#repo=unsloth/Inkling-2-Mini-GGUF&quant=UD-IQ4_XS&ctx=32768&kv=f16&vram=7&ram=17&cache=auto) | 15.73 GB | 4 GiB | 6.01 GiB | 14.08 GiB |
| [gpt-oss-20b Q8_0](https://paul-cch.github.io/which-gguf/moe/#repo=unsloth/gpt-oss-20b-GGUF&quant=Q8_0&ctx=32768&kv=f16&vram=7&ram=13&cache=auto) | 12.11 GB | 5 GiB | 6.43 GiB | 10.72 GiB |
| [gpt-oss with extra VRAM](https://paul-cch.github.io/which-gguf/moe/#repo=unsloth/gpt-oss-20b-GGUF&quant=Q8_0&ctx=32768&kv=f16&vram=11&ram=13&cache=auto) | 12.11 GB | 8 GiB | 9.42 GiB | 10.72 GiB |

Across the 117 builds that could use a larger request, the median increase in planned GPU memory was 3.00 GiB. llama.cpp caches whole expert slots, so the change in allocated bytes can differ from the change in request size. A larger cache can still be slower. We measured buffer sizes with software Vulkan. We did not measure speed, peak memory or output quality on a physical GPU.

## When does VRAM matter more?

| Available VRAM and RAM | Context | KV | Fit now | With 4 GiB more RAM | With 4 GiB more VRAM |
| --- | ---: | --- | ---: | ---: | ---: |
| [7 and 13 GiB](https://paul-cch.github.io/which-gguf/moe/ram-or-vram/) | 32K | F16 | 163 | 246 | 163 |
| [3 and 20 GiB](https://paul-cch.github.io/which-gguf/moe/ram-or-vram/#vram=3&ram=20) | 32K | F16 | 226 | 267 | 296 |
| [5 and 13 GiB](https://paul-cch.github.io/which-gguf/moe/ram-or-vram/#vram=5&ram=13&ctx=65536) | 64K | F16 | 141 | 205 | 163 |
| [5 and 13 GiB](https://paul-cch.github.io/which-gguf/moe/ram-or-vram/#vram=5&ram=13&ctx=65536&kv=q8_0) | 64K | Q8_0 | 163 | 244 | 163 |

At 64K with 5 GiB of free VRAM, switching keys and values to Q8_0 brought the **same 22 extra builds** within budget as adding 4 GiB of VRAM. Individual expert cache budgets differ. Try your own prompts before relying on a lower precision for a long conversation.

## What counts as a fit?

We count a repository and quantization label once, including all its shards. The 614 builds span 30 model names. Some have many more quantizations than others. At 32K, the original 163 builds span 13 model names. The 246 with extra system RAM span 20. At 64K, 16 builds have no plan at that length. We keep them out of both the fit and over-budget counts.

For each build, we use the [same settings and byte limits](README.md#what-counts-as-a-fit) as the calculator. We sum model, context and compute allocations for each device separately. We take the largest tested expert cache request that fits both limits without a warning. A working zero request counts. The GPU still holds other eligible layers.

The planner uses one sequence and a single software Vulkan device. A different layer split, backend or context can give a different result. These comparisons assume separate pools of RAM and VRAM. They exclude shared-memory machines, extra vision projectors and draft models.

## Reproduce the comparison

Use a checkout of this repository with Python 3.10+ and PyArrow. We used Python 3.12 and PyArrow 27.0.0. The independent [Python script](upgrade.py) checks the SHA-256 of the [v1.7.0 Parquet table](https://huggingface.co/datasets/paulccg/which-gguf/blob/v1.7.0/data/moe_plans.parquet). The [browser code](../../docs/moe/ram-or-vram/compare.js) reads the grouped JSON plans.

```sh
python3 tools/moe/upgrade.py > example.csv
cmp example.csv docs/moe/ram-or-vram/example.csv
python3 tools/moe/upgrade.py --vram 3 --ram 20 > small.csv
python3 tools/moe/upgrade.py --vram 5 --ram 13 --ctx 65536 > long.csv
python3 tools/moe/upgrade.py --vram 5 --ram 13 --ctx 65536 --kv q8_0 > long-q8.csv
node --test tests/upgrade.test.js
```

The `zero_` columns show the uncached allocation. The `now_`, `ram_` and `vram_` columns show the selected request and planned allocations for the current, extra RAM and extra VRAM cases. Empty cells mean no qualifying plan. A zero in `requested_mib` means the plan fits with caching off. One GB is 10⁹ bytes. One GiB is 2³⁰ bytes.

```sh
python3 - <<'PY'
import csv
from statistics import median

for name in ("example", "small", "long", "long-q8"):
    with open(name + ".csv", newline="") as stream:
        rows = list(csv.DictReader(stream))
    fits = [sum(r[k + "_requested_mib"] != "" for r in rows) for k in ("now", "ram", "vram")]
    gains = [
        int(r["vram_device_bytes"]) - int(r["now_device_bytes"])
        for r in rows if r["now_requested_mib"] and
        int(r["vram_requested_mib"]) > int(r["now_requested_mib"])
    ]
    print(name, fits, len(gains), round(median(gains) / 2**30, 2))
PY
```

[Inspect the full table on Hugging Face](https://huggingface.co/datasets/paulccg/which-gguf/viewer/moe_plans/train) · [Data license](../../data/LICENSE.md)
