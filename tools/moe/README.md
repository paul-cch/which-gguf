# Can a 15.73 GB model fit on an 8 GiB GPU?

**Yes, on paper, if you also have enough free system RAM.** For [Inkling 2 Mini UD-IQ4_XS](inkling.md) with a 32K F16 context, a 4 GiB expert cache request gave **6.01 GiB of VRAM and 14.08 GiB of system RAM**. The next request we tested, 5 GiB, missed a 7 GiB VRAM budget by 5.23 MiB.

Using `--moe-cache-fit`? [Read your server log or preview 614 builds without the weights](https://paul-cch.github.io/which-gguf/moe/auto/). The fitter can change the microbatch as well as the cache. [See how the printed MiB compare with the actual request](auto/#rounding).

[Replay expert traffic](replay/). With a 4 GiB cache, Inkling’s CPU route gave an estimated 43.11 GiB of expert uploads on 256 story tokens and 60.15 GiB on 256 tokens of Python. Compare the same route at other sizes or [open your own trace](https://paul-cch.github.io/which-gguf/moe/replay/).

Moving some expert layers to the CPU instead? [Compare `-ncmoe` on 55 Qwen4 builds](https://paul-cch.github.io/which-gguf/moe/layers/) or [run the check on your own GPU](experts.md). On Qwen4 35B, the same two layers shifted 832 MiB on Metal and zero on software Vulkan.

[Try your own budgets](https://paul-cch.github.io/which-gguf/moe/) · [Get the offline calculator](https://github.com/paul-cch/which-gguf/releases/download/v1.7.0/moe.html) · [Browse the data](https://huggingface.co/datasets/paulccg/which-gguf/viewer/moe_plans/train)

[![Inkling 2 Mini, 32K tokens and a 4 GiB expert cache request. The software Vulkan plan uses 6.01 GiB of GPU memory and 14.08 GiB of system memory.](../../docs/moe/preview.png)](https://paul-cch.github.io/which-gguf/moe/)

A mixture-of-experts model uses only some of its experts for each token. llama.cpp can keep the routed weights on the host and cache copies of frequently used experts on the GPU. The more room a long conversation takes up, the less room you have for those copies.

## Where would another 4 GiB help?

With 7 GiB of VRAM and 13 GiB of system RAM available at 32K F16, extra RAM let **83 more builds** fit. Extra VRAM let **117 of the 163** that already fit use a larger expert cache request. On a smaller card with more host memory, extra VRAM brought more builds within reach.

[Compare your own budgets](https://paul-cch.github.io/which-gguf/moe/ram-or-vram/) · [Reproduce the counts from Parquet](ram-or-vram.md)

## How long is your conversation?

These examples all use one sequence, F16 keys and values and the same two memory budgets at both context lengths. The last two columns give the largest tested expert cache request that fit without a warning. A larger cache can still be slower. We measured buffer sizes with **software Vulkan**. We did not measure speed, peak memory or answer quality.

| Unsloth file | Download | Available VRAM | Available RAM | At 32K | At 64K |
| --- | ---: | ---: | ---: | ---: | ---: |
| [gpt-oss-20b Q8_0](https://paul-cch.github.io/which-gguf/moe/#repo=unsloth/gpt-oss-20b-GGUF&quant=Q8_0&ctx=32768&kv=f16&vram=5&ram=13&cache=auto) | 12.11 GB | 5 GiB | 13 GiB | 3 GiB | 2 GiB |
| [Inkling 2 Mini UD-IQ4_XS](https://paul-cch.github.io/which-gguf/moe/) | 15.73 GB | 7 GiB | 20 GiB | 4 GiB | 3 GiB |
| [Qwen4 35B A3B UD-Q4_K_M](https://paul-cch.github.io/which-gguf/moe/#repo=unsloth/Qwen4-35B-A3B-GGUF&quant=UD-Q4_K_M&ctx=32768&kv=f16&vram=11&ram=40&cache=auto) | 35.18 GB | 11 GiB | 40 GiB | 8 GiB | 6 GiB |

At 32K, Qwen4 has only 241 MiB left in its GPU budget. Leave room for the driver, other applications and llama.cpp before you enter either budget. A Mac or integrated GPU may share one pool. This table assumes a discrete GPU.

## Check your GPU first

Get [which-gguf-device.pyz](https://github.com/paul-cch/which-gguf/releases/download/v1.7.0/which-gguf-device.pyz), Python 3.10+ and a recent build of [llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/b13638) with your GPU backend. Put `llama-fit-params` on your path. Compare the uncached plan with 4 GiB and 5 GiB requests.

```sh
python3 which-gguf-device.pyz unsloth/Inkling-2-Mini-GGUF \
  --quant UD-IQ4_XS --context 32k --kv f16 --gpu-layers all \
  --moe-cache-mib 0,4096,5120 --offline --json
```

Select one device with `--device CUDA0` or another name from `llama-fit-params --list-devices`. The helper uses sparse temporary files with the original tensor shapes, offsets and types. Use a filesystem that supports sparse files. The helper removes the files when it finishes. If you have the GGUF, substitute `--file /path/to/first.gguf` for the repository and `--quant`.

Paste the JSON into the [log viewer](https://paul-cch.github.io/which-gguf/device/). Compare both totals and check that device use actually increased. The command plans allocations. It does not download the weights or run inference. To try the model, check its terms, download all parts and use the planner’s flags with your local `llama-cli -m` command.

## Search from the terminal

The [offline Python calculator](https://github.com/paul-cch/which-gguf/releases/download/v1.7.0/which-gguf-moe.pyz) includes the Vulkan plans. It uses no installed runtime beyond Python. To check a specific file, paste a public Hugging Face URL, including a link to a later shard, or use `owner/repo:LABEL`.

```sh
python3 which-gguf-moe.pyz --vram 7 --ram 20 -c 32k --limit 5
python3 which-gguf-moe.pyz unsloth/Inkling-2-Mini-GGUF:UD-IQ4_XS \
  --vram 7 --ram 20 -c 32k --cache 5120 --json
```

The first search finds **296 of 614 builds across 22 model names** within both budgets. The second keeps the over-budget result visible and reports the shortfall in bytes. Use `--all` for search results that include missing or over-budget plans. The same arguments work with `which-gguf-moe` and the [`hf gguf moe` extension](https://github.com/paul-cch/hf-gguf). They fetch the pinned index once, check its SHA-256 and cache it locally.

## What counts as a fit?

1. Add model, context and compute allocations for each device separately. Compare the exact bytes with the available amounts. The llama.cpp CLI rounds each component and total down to whole MiB. On Inkling, enabling the cache adds 12 KiB on the host, invisible at that precision.
2. Keep the experts on the CPU for every plan, including the zero request. `-ngl all` requests offload of other eligible layers. `--no-repack` keeps host weights readable by the cache in this build. Actual allocations depend on the backend.
3. Count the expert cache and KV cache in the context column. The KV cache holds the conversation. The expert cache holds copies of weights. A request is a budget. Caching whole slots can leave part of it unused. The host can still hold weights that the device also uses.
4. **Auto** chooses the largest tested request within both budgets that increased device use over the zero request without a cache warning. If none qualifies, it shows the zero request where available. An explicit choice can show a warning or shortfall. No launch flags appear for those rows or missing plans.
5. The [automatic `--moe-cache-fit` option](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/docs/moe-cache.md) makes choices at model load. The calculator compares fixed requests. It excludes extra vision models, speculative decoding and multiple concurrent prompts. On-demand reads or mapping can reduce the resident set. Driver and runtime overhead can raise peak usage.

## What went into the data?

We found 614 builds in 46 repositories with routed expert tensors in the [2,185-build snapshot](../../docs/catalog.json). The [inventory](../../data/moe-builds.csv) follows the [`--cpu-moe` expression](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/common/common.h#L1339). Count each physical tensor once. Inkling shares weights across layers. Some files also contain prediction blocks that stay unloaded. The on-disk sum of routed weights alone cannot tell you the planned host allocation.

We ran the planner for 601 distinct combinations of sizing templates, payload lengths and cache grids. The same geometry can appear in more than one file. We used one software Vulkan device on Linux x86-64, Flash Attention, 512 batch tokens, 128 microbatch tokens and two CPU threads. The launcher restricts the context to powers of two from 2K through 64K and stops at the model limit. A pilot at 128K hit an unsupported `SET_ROWS` operation. We used matching F16, Q8_0 or Q4_0 types for both keys and values. The GPU cache requests were 0, 1, 2, 3, 4, 5, 6, 8, 12, 16 and 24 GiB, capped at the size of the routed tensors.

The [grouped archive](../../docs/moe/plans.json.gz) has **100,539 distinct plans**. [Parquet](../../data/moe_plans.parquet) expands them to **102,789 rows** with one per build and tested setting. `plan_group` identifies the shared inputs. The table keeps the source revision, shard count, on-disk bytes, context limit, raw allocations, differences from the uncached reference and warnings. `borrow_bytes` was zero throughout this run.

We compared [414 reports](../../data/moe-cli.csv) from the official `llama-fit-params` executable with the byte-level planner. All six components and both totals agreed after conversion to whole MiB. This checks our use of the same llama.cpp library. [Twelve additional comparisons](../../data/inkling-moe-check.json) replaced the Inkling template with the original 11,980,000-byte header. Every byte count agreed. See the [original-header procedure](inkling.md#check-the-evidence).

## Reproduce the plans on Linux

The reference used [b13638](https://github.com/ggml-org/llama.cpp/tree/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4) and Mesa lavapipe `23.2.1-1ubuntu3.1~22.04.4`. Use a C++17 compiler, Git, curl, a Vulkan loader and the Mesa software ICD. Adjust the ICD path if your distribution uses a different filename. The commands below run from the project root and use fresh output directories. Run them in a separate checkout if you want to keep the original exports.

```sh
set -eu
work=$(mktemp -d)
git clone --branch b13638 --depth 1 https://github.com/ggml-org/llama.cpp.git "$work/llama"
curl -fL https://github.com/ggml-org/llama.cpp/releases/download/b13638/llama-b13638-bin-ubuntu-vulkan-x64.tar.gz \
  -o "$work/release.tar.gz"
echo "e5cccb60b9e434a8a45cd838684c584ea2aa761d6d855e194241283645d9095d  $work/release.tar.gz" | sha256sum -c -
mkdir "$work/bin"
tar -xzf "$work/release.tar.gz" --strip-components=1 -C "$work/bin"
export LD_LIBRARY_PATH="$work/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json
export GGML_VK_VISIBLE_DEVICES=0 GGML_VK_DISABLE_COOPMAT=1 GGML_VK_DISABLE_COOPMAT2=1 LP_NUM_THREADS=2
bash tools/moe/build.sh "$work/llama" "$work/bin" "$work/moe-plan"
python3 tools/moe/measure.py --planner "$work/moe-plan" --lib "$work/bin" --output "$work/one"
```

The last command checks just Inkling UD-IQ4_XS with F16. It should produce 54 rows. For the full set, allow several hours on a small CPU. Use a separate output directory for each backend. The scripts resume from saved per-input reports.

```sh
for kv in f16 q8_0 q4_0; do
  python3 tools/moe/measure.py --planner "$work/moe-plan" --lib "$work/bin" \
    --output "$work/grid" --all --kv "$kv"
done
python3 tools/moe/cli_check.py --binary "$work/bin/llama-fit-params" --output "$work/checks"
python3 tools/moe/export.py --runs "$work/grid" --cli "$work/checks"
```

The last step validates the measurements against the CLI and the Inkling header before writing the browser archive and verification CSV. The next two commands require PyArrow. We used Python 3.12 and PyArrow 27.0.0.

```sh
python3 tools/moe/inventory.py --out "$work/inventory.csv"
cmp data/moe-builds.csv "$work/inventory.csv"
python3 tools/moe/export_table.py
```

The Python CLI checks the digest of the published archive before decompressing it. If you rebuild with a different runtime or compression library, compare the decoded data before changing that digest in your local copy.
