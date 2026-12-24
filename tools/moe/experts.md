# How much VRAM does `-ncmoe` save?

**[Compare all 55 builds and check your own GPU](https://paul-cch.github.io/which-gguf/moe/layers/)** · [Planner reports](../../data/qwen4_expert_windows.parquet) · [Device viewer](https://paul-cch.github.io/which-gguf/device/)

`-ncmoe 16` asks llama.cpp to keep the routed experts in layers 0 through 15 on the CPU. The change in GPU memory depends on where those tensors would have gone in the first place.

On Unsloth’s [Qwen4 35B UD-IQ4_XS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ4_XS), changing `-ncmoe 14` to `16` covers **832 MiB** of additional weights. We saw that exact shift on Apple Metal and zero change on software Vulkan. Both used llama.cpp [b13368](https://github.com/ggml-org/llama.cpp/tree/7b923e60af99239b876f33c192b736623ab573cf), one 32K context, Q8_0 keys and values, Flash Attention, 512 batch tokens and 128 microbatch tokens.

| Backend | `-ncmoe` | Device weights | Host weights | Device total | Host total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Apple Metal | 14 | 12,831 | 17,144 | 13,494 | 17,159 |
| Apple Metal | 16 | 11,999 | 17,976 | 12,662 | 17,991 |
| Apple Metal | 18 | 11,167 | 18,808 | 11,830 | 18,823 |
| Software Vulkan | 14, 16 or 18 | 1,617 | 28,357 | 2,147 | 28,481 |

All columns use whole MiB from `llama-fit-params`. The planner read file geometry without loading the weights or generating text. These are logical allocations. **A Mac uses one physical memory pool.** Each Metal row above adds up to 30,653 MiB. Moving weights between columns didn’t reduce that sum. Memory mapping and lazy reads can reduce resident usage. The driver and runtime can also need extra space.

The [paired CSV](../../data/qwen4-expert-backends.csv) covers 55 builds, five settings and two backends. At `-ncmoe 40`, all 55 Metal plans shifted weights away from the device compared with zero. On software Vulkan, 10 showed the same shift as Metal, 12 showed a smaller shift and 33 showed none. The controls hold the llama.cpp commit and options fixed. Platform, hardware, driver and compiler differ.

## Why a fixed amount per layer can give the wrong answer

Thirty-five of the 55 builds vary in expert weight size across the 40 main blocks. For example, [Unsloth UD-IQ2_XXS](https://paul-cch.github.io/which-gguf/moe/layers/#quant=UD-IQ2_XXS&from=20&to=36) goes from 206 MiB to 262 MiB per block. In [bartowski Q4_K_L](https://paul-cch.github.io/which-gguf/moe/layers/#repo=bartowski/Qwen4-35B-A3B-GGUF&quant=Q4_K_L&from=0&to=40), the smallest block holds 432 MiB and the largest 816 MiB.

We matched all 6,600 routed tensors in the main blocks by name, shape, type and size. We also checked the source revision, shard, file digest and offset in the [tensor inventory](../../data/tensor_layouts.parquet) against the sizing archive and file list. Fifty-one builds also contain a block 40 for multi-token prediction. The sum for the main model excludes it. The calculator shows its routed weight size separately.

The Metal planner moved exactly the requested amount of device model memory at all 2,200 one-layer steps. That tells us where the weights went. It does not tell us how much total memory the GPU saved. For UD-IQ4_XS at 32K with Q8_0, the first step moves 416 MiB of weights and shrinks the Metal device total by 383 MiB. The compute buffer grows by 33 MiB.

At 256K with 14 layers of CPU experts, the sum on the Mac was 36,810 MiB with F16, 33,815 MiB with Q8_0 and 32,215 MiB with Q4_0. Those numbers include the entire memory-mapped n-gram table. The OS can fault in its pages on demand. Lower cache precision can affect output quality.

## Check your own GPU

For an offline check, save the [Python bundle](https://github.com/paul-cch/which-gguf/releases/download/moe-v0.2.0/which-gguf-device.pyz), [Qwen4 comparison](https://github.com/paul-cch/which-gguf/releases/download/v1.8.0/qwen4-experts.html) and [device viewer](https://github.com/paul-cch/which-gguf/releases/download/moe-v0.2.0/llama-memory.html). Open the comparison, select a build and copy its command. Run it beside the Python bundle and paste the resulting JSON back into the comparison. The page checks the file revision and settings and leaves your local device totals out of shared links. You can also use the standalone script below.

1. Put `llama-fit-params` from a compatible llama.cpp build on your PATH. We used builds 13368 and 13638. Run `llama-fit-params --list-devices` to check that it sees your GPU.
2. Save [which_gguf_device.py](../../which_gguf_device.py) from this revision. It uses Python 3.10 or later and the standard library. The v1.7.0 Python bundle predates the layer option.
3. Run this in the same folder. It compares five settings on the same weights.

```sh
python3 which_gguf_device.py unsloth/Qwen4-35B-A3B-GGUF \
  --quant UD-IQ4_XS -c 32k --kv q8_0 --n-cpu-moe 0,14,16,18,40
```

The first run can fetch the [4.78 MB sizing archive](https://huggingface.co/datasets/paulccg/which-gguf/blob/v1.3.0/geometry/gguf-templates.tar.xz). The helper verifies its SHA-256. To stay offline, put `gguf-templates.tar.xz` beside the script and add `--offline`. Temporary sparse files can appear as large as real models in a directory listing. The program checks for sparse file support first and removes its temporary folder after the check.

- Use `--n-cpu-moe 0..40` for every setting from zero through 40. Each value starts a local planner process. The maximum for an indexed build is its main layer count.
- Use `--device CUDA0` or another installed device name to restrict the plan to one device. The default lets llama.cpp choose. Check every GPU and the host.
- With your own file, replace the repository and `--quant` with `--file /path/to/first.gguf`. Keep the complete set of shards together. Check the layer count and model type yourself in this mode.
- Add `--json` for a portable report. It includes the placement settings and whole-MiB quantities. The helper drops local paths, private device descriptions and system free-memory readings.
- Check **total** memory as well as model weights. Moving the first expert tensors can change the compute buffers. Use the smallest tested count that keeps both totals within your available budgets after reserves. Check speed and peak memory on a real workload before choosing your final settings.

The underlying command for one local model is

```sh
llama-fit-params --offline --fit-print on --log-jsonl -m ./first.gguf \
  -ngl all --no-repack -ncmoe 16 -c 32768 -fa on -ctk q8_0 -ctv q8_0 \
  -b 512 -ub 128 -t 2
```

`-ngl all` requests offload of eligible layers. Only the [routed tensors in the first N blocks](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/common/common.h#L1339-L1358) get the CPU override. This leaves other weights such as attention and shared experts under normal placement rules. The command keeps repacking off, with no expert cache, extra vision model or speculative draft. The [GPU expert cache](README.md) is a separate way to keep selected copies on the GPU.

## What did the software driver do?

We also checked [614 builds at 32K with an F16 KV cache](../../data/moe-expert-samples.csv). Every build has three rows from the official Linux Vulkan executable b13638. We used zero, half the main layers rounded down, and all main layers.

- In 234 builds the device model allocation fell between zero and the last setting.
- In 380 builds all eight memory figures stayed the same across the three settings.
- For all 614 builds, the last setting matched the [`--cpu-moe` plan with zero cache](../../data/moe_plans.parquet) in all eight whole-MiB fields.

These counts describe one Mesa lavapipe software driver. For example, each of the three routed tensors in an IQ4_XS layer above is at least 136 MiB. This driver limits a storage buffer range to 128 MiB. The [Vulkan support check](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/ggml/src/ggml-vulkan/ggml-vulkan.cpp#L20118-L20154) can reject an operation at that boundary. A discrete GPU can have different limits and supported operations.

## Compare a local run with the two backends

The [source tag](https://github.com/ggml-org/llama.cpp/releases/tag/v1.2.0) and [b13368 binaries](https://github.com/ggml-org/llama.cpp/releases/tag/b13368) share commit `7b923e60af99239b876f33c192b736623ab573cf`. The two reference runs used the Homebrew 1.2.0 build on Apple M3 and the official Ubuntu Vulkan x64 archive on Mesa lavapipe. The latter archive has SHA-256 `cf3808175fe69d93f2b5283a9585638603cb61a7b4e6bb7e03fc2f8994ebddd5`. We disabled Vulkan cooperative matrix extensions. The Apple and Linux rows use different operating systems, drivers and compilers.

Run the matching command from this checkout. The comparison prints all differences, including compute buffers. A different driver or model runtime can give different numbers.

```sh
python3 tools/moe/paired.py --device MTL0 --build unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS
python3 tools/moe/paired.py --device Vulkan0 --build unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS
```

Omit `--build` and its argument to compare all 55. Each backend has 275 rows. We report the GPU and host columns separately so you can see which quantities changed.

## Reproduce the full comparison

The [6,693-row table](../../data/qwen4_expert_windows.parquet) uses the same eight memory columns and source identifiers as the smaller CSV. There are 3,613 Apple Metal plans and 3,080 software Vulkan plans.

- At 32K with Q8_0, both backends cover every integer count from 0 to 40 for all 55 builds.
- At 32K and 128K, both cover F16, Q8_0 and Q4_0 at 0, 14 and 40. Repeated settings count once.
- At 256K, Metal covers those same three settings for all builds and every setting with Q8_0 for Unsloth UD-IQ4_XS. The software Vulkan executable aborted in the 256K checks with F16 and Q8_0. We left that window out of the Vulkan table. A missing row is not a zero.

Use Python 3.10+ and the two b13368 builds listed above. Run the first command on the Mac and the second on the Linux reference system. Each command reads the pinned local templates. It skips existing reports, so use a new directory when changing binaries. Use `--build unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS` on either command for a single-file trial.

```sh
python3 tools/moe/expert_windows.py --device MTL0 --out metal
python3 tools/moe/expert_windows.py --device Vulkan0 --out vulkan
```

Bring the two complete report folders together on a machine with PyArrow. This compares the published browser data, the offline example and every row in the table. The reference checks expect the same measurements. With different hardware, use the device viewer to explore your own totals.

```sh
python3 tools/moe/expert_export.py --metal metal --vulkan vulkan
```

To generate files without changing this checkout, append `--write --root /path/to/empty/output`. The planner records memory in whole MiB. The exported totals come directly from the CLI, which rounds each field down independently. The [local viewer](https://paul-cch.github.io/which-gguf/device/) reserves another MiB per reported buffer row before recommending the lowest fitting setting.

## Where did the 6,600 expert tensors start?

We checked the actual buffer type assigned by llama.cpp b13638 on the same software Vulkan driver. Before any CPU override, 2,270 tensors started on the device and 4,330 on the host. Every device tensor was 110 MiB or smaller. Every host tensor was 136 MiB or larger. That split agrees with the 128 MiB storage buffer range on this driver. There are no examples in the gap to test the exact boundary.

Ten builds started with all 120 main expert tensors on the device. Twelve had a mix. The other 33 already had all 120 on the host. Check the [live block readout](https://paul-cch.github.io/which-gguf/moe/layers/) before treating the size of a layer as a VRAM saving. Your GPU can have a different allocation.

In the [byte table](../../data/qwen4_expert_layers.parquet), `device_mask` has three digits per block, in gate, up, down order. A `1` is a device tensor. The first three digits describe block 0. `requested_expert_bytes` gives the size of all routed tensors under the CPU override. `moved_expert_bytes` counts only tensors that started on the device. The device model allocation fell by precisely this amount and the host model allocation grew by it in every plan.

There are 2,255 model placements, each with 21 context plans. We read the placement once before creating those contexts. The 47,355 rows cover 55 builds, counts 0–40, three KV types and powers of two from 2K to 128K. We also ran 495 settings with the official b13638 command. The model allocations match the b13368 software Vulkan run at 32K with Q8_0 after truncating each to whole MiB. Compute buffers can differ between versions. We make no prediction about throughput.

## Reproduce the 614 checks

Follow the [Linux reference environment](README.md#reproduce-the-plans-on-linux) through the exported Vulkan settings. Run from the project root with a new output directory. Reports use the device `Vulkan0`.

```sh
python3 tools/moe/expert_samples.py --binary "$work/bin/llama-fit-params" --out "$work/samples"
python3 tools/moe/expert_samples.py --out "$work/samples" --export "$work/experts.csv"
cmp "$work/experts.csv" data/moe-expert-samples.csv
```

Each row lists the repository, label, pinned revision, main layer count, CPU expert setting, context and KV format. Eight memory fields follow. They give model, context, compute and total MiB for the device and then the host. The executable rounds every field down independently. Don't infer a total by adding its three displayed parts.

For the finer Qwen4 test, [layers.cpp](layers.cpp) checks the planned location and size of each routed tensor before creating the contexts. [layers.py](layers.py) checks that the shifted tensor sizes match both model-buffer deltas to the byte. [layers_cli.py](layers_cli.py) checks the results with the official executable and includes controls without an override and with `--cpu-moe`.

```sh
bash tools/moe/build.sh "$work/llama" "$work/bin" "$work/layers" layers
model=unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS
python3 tools/moe/layers.py --planner "$work/layers" --lib "$work/bin" --out "$work/placements" --build "$model"
python3 tools/moe/layers_cli.py --binary "$work/bin/llama-fit-params" --out "$work/cli" --build "$model"
```

Omit `--build "$model"` on both commands to measure all 55 Qwen4 35B builds. The byte planner checks 41 placements, three KV types and seven window sizes per build. Use a fresh directory per backend and library version. The scripts skip existing per-build records.

With the complete Linux outputs, add the two b13368 directories above and run both checks. The first checks the byte table, 495 controls and both backend tables. The second reconstructs the browser’s initial locations from the published byte table and checks each override against the tensor sizes.

```sh
python3 tools/moe/expert_export.py --metal metal --vulkan vulkan \
  --byte-plans "$work/placements" --cli "$work/cli"
python3 tools/moe/placements.py
```

Use `--write` with `placements.py` to regenerate `docs/moe/layers/locations.js`.
