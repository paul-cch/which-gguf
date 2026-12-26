# Can I check VRAM before downloading a GGUF?

Yes, if you have a recent `llama-fit-params` for your GPU. You can try it on an 11.29 GB Muse Glimmer file with a 32K context. The check reads the start of the GGUF, builds a temporary sizing file and asks your installed llama.cpp where it would put each buffer. You can use it for models outside the [Which GGUF?](https://huggingface.co/spaces/paulccg/which-gguf) index.

## Try it

1. Install a [llama.cpp build](https://github.com/ggml-org/llama.cpp/releases/tag/b13638) with your backend and put `llama-fit-params` on your PATH. Check `llama-fit-params --list-devices`. A CPU build can only plan for CPU.
2. Get [which-gguf-device.pyz](https://github.com/paul-cch/which-gguf/releases/download/v1.11.0/which-gguf-device.pyz). Check its [SHA-256](https://github.com/paul-cch/which-gguf/releases/download/v1.11.0/SHA256SUMS). Use Python 3.10 or later in a folder without a `fit.json`.
3. Check that you trust the publisher. Run the command below for [Magnitude’s IQ3_XXS](https://huggingface.co/magnitudedev/Muse-Glimmer-1.5-30B-GGUF/blob/a0b873f58bfa56735dbf948ca50f84178e1c7754/IQ3_XXS/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf). To check a different model, [open its link in the inspector](https://paul-cch.github.io/which-gguf/inspect.html), choose a context and cache, then **Check GPU split**.

```sh
python3 -I which-gguf-device.pyz --hub https://huggingface.co/magnitudedev/Muse-Glimmer-1.5-30B-GGUF/blob/a0b873f58bfa56735dbf948ca50f84178e1c7754/IQ3_XXS/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf -c 32768 --kv q8_0/q4_0 --gpu-layers 0,26,all --save fit.json
```

[Open fit.json](https://paul-cch.github.io/which-gguf/device/) and enter the RAM and VRAM you can spare after the OS, other apps and runtime overhead. The file stays in your tab. The [offline viewer](https://github.com/paul-cch/which-gguf/releases/download/v1.11.0/llama-memory.html) works too. Want to see the result first? [Save this example](glimmer.json).

For the [Hugging Face CLI extension](https://github.com/paul-cch/hf-gguf#install) 1.9 or later, substitute `hf gguf fit` for `python3 -I which-gguf-device.pyz`. You can also use `--hub OWNER/REPO:QUANT` when a single build matches. A full file URL can point to any numbered part. The report records the resolved revision, filenames, advertised hashes and header hashes. A full-file checksum still requires the whole download.

## Pick a split

For a graphics card with separate VRAM, enter the **usable** GiB in each pool. This example leaves 12 GiB of RAM and 6 GiB of VRAM for the model. We use Unsloth’s 13.12 GB Glimmer here. Magnitude’s file above has a different layout.

```sh
hf gguf fit unsloth/Muse-Glimmer-1.5-30B-GGUF --quant UD-IQ3_XXS -c 32k --kv q8_0/q4_0 --ram 12 --vram 6
```

With the standalone download, replace `hf gguf fit` with `python3 -I which-gguf-device.pyz`. The extension needs version 1.11 or later. Run `hf extensions update gguf` to update it.

[Try the 6 GiB example](https://paul-cch.github.io/which-gguf/device/#pick). On our Linux software Vulkan build, the largest request within both budgets was **26 layers**. Stepping up to 27 would require 162 MiB more VRAM than we allowed. Even requesting all layers leaves some buffers in system RAM.

| Layers requested | GPU MiB | System RAM MiB including repacked weights |
| ---: | ---: | ---: |
| 25 | 5,883 | 7,115 |
| 26 | 6,100 | 6,897 |
| 27 | 6,306 | 6,692 |

The tool prints a pinned `hf download` command for the required shards and a text-only `llama-server` command for one slot. **Neither command runs automatically.** Add `--dry-run` to the download command to check the files first. Use a fresh directory, check free disk space and review the publisher’s terms. For `--file` the suggested server command uses `./model.gguf`. Substitute the quoted path to your actual file or first shard.

### Choose a budget

- **Automatic.** Add `--pick` without budgets. The local tool checks available RAM and the devices in `llama-fit-params --list-devices`. Each automatic budget sets aside 10% or 1 GiB, whichever is larger. With a GPU it requires room in device memory and room for both allocations combined in system memory. This can rule out a working split on a discrete GPU. For separate memory, set `--ram` and `--vram` yourself.
- **Mac or integrated GPU.** Use `--unified 12` for a single usable budget of 12 GiB. Logical allocations can overlap in shared physical memory.
- **CPU only.** Use `--device none --ram 12`. With multiple GPUs, name one for the search, for example `--device CUDA0`. To inspect multiple cards together, omit the budget and `--pick` and compare the rows in the viewer.
- **Reserve first.** Entered budgets are the space left after the OS, other apps and runtime overhead. The check adds 1 MiB per allocation row to cover rounding. It counts separate CPU buffers such as `CPU_REPACK`. No fixed margin can guarantee a successful load.

Linux automatic mode checks `MemAvailable` and visible cgroup memory limits. Other systems need [psutil](https://psutil.readthedocs.io/), included with the extension, or an explicit budget. Results change as other programs use memory. Paths to local models, free-memory readings and device descriptions stay out of JSON reports.

### What gets tested?

The search requests `-ngl all` first, then checks lower counts one at a time through zero until it finds a match. It includes the output slot, loops and known draft layers. It never assumes that each additional layer has the same cost. With an explicit list or range it checks every request in that list. You can compare expert settings separately.

```sh
# Largest expert cache request within both budgets
hf gguf fit unsloth/Inkling-2-Mini-GGUF --quant UD-IQ4_XS -c 32k --ram 20 --vram 7 --moe-cache-mib 0,1024,2048,3072,4096,5120,6144

# Fewest expert layers on the CPU within a shared budget
hf gguf fit unsloth/Qwen4-35B-A3B-GGUF --quant UD-IQ4_XS -c 32k --kv q8_0 --unified 30 --n-cpu-moe 0..40

# Check an existing model offline with automatic limits
hf gguf fit --file ./model.gguf --offline --pick
```

On our Vulkan build the Inkling example picked a 4,096 MiB cache request, with 6,158 MiB on the device and 14,415 MiB of RAM. Increasing the request to 5,120 MiB took the device to 7,173 MiB. The model has 24 physical blocks and 48 cache slots. The CPU expert layer count uses the physical blocks.

Add `--save fit.json` to write a new report or `--json` for machine-readable output. The zero-based `selection.index` points into `runs`. Exit code 0 with `selection.state` set to `fit` means a tested request passed. Exit code 3 with `over` means none passed. In that case the closest request minimizes the sum of the budget shortfalls, with no server or download command. An incomplete or unsupported plan stops the search. If Vulkan rejects a KV cache write, try `--no-kv-offload` or a shorter context. One 128K Qwen3 4B F16 check needed 18,432 MiB of KV cache alone with the cache in RAM.

The largest request may be slower than another setting. Drivers can keep weights in RAM at `-ngl all`. Image inputs, draft models, extra slots and driver workspaces can change allocations. Keep the planner and server on the same build with the same backend and check the startup log before a long run.

### Check the evidence

We compared nine searches with [379 exhaustive settings](../../data/fit-picker.json) on software Vulkan. The searches checked 142 plans and made the same nine choices, including two over budget. We also verified the suggested filenames, revisions and lengths for all 2,185 archived builds, including 199 split builds, against the catalog. That checks the commands without running thousands of downloads.

[Four server starts with real weights](server.md) show how the temporary buffers can differ. From the repository root, recheck both experiments with Python 3.10 or later. This reads the bundled numbers and runs the selection code offline.

```sh
python3 -I tools/fit/check_pick.py
```

## What fits?

We used software Vulkan on Linux with llama.cpp [b13638](https://github.com/ggml-org/llama.cpp/tree/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4). In this example 7 GiB of VRAM and 11 GiB of system RAM are available for the model. The cache uses Q8 keys and Q4 values.

| Requested GPU layers | Device MiB | Host MiB | CPU_REPACK MiB | Total system RAM MiB | Within both budgets |
| ---: | ---: | ---: | ---: | ---: | :--- |
| 0 | 104 | 10,342 | 721 | 11,063 | Yes |
| 26 | 4,687 | 5,758 | 721 | 6,479 | Yes |
| All | 9,569 | 826 | 721 | 1,547 | No |

**26 is the largest tested request within both budgets.** Try `--gpu-layers 27,30,33,36,39` to look between 26 and all. Some buffers stay on the host even when you request every layer. The viewer adds 1 MiB per row for rounding when selecting a setting. For multiple GPUs it checks each against the same budget. For unified memory, select one pool to add the logical allocations. Shared mappings can affect physical use.

These are planned text allocations. Driver overhead, image inputs and actual peak use can change the answer. We did not measure throughput or physical GPU use here. Run the check on your machine before relying on the numbers.

## Other ways to run

```sh
# Use a local model. For a split, give the first part and keep the others beside it.
python3 -I which-gguf-device.pyz --file ./model.gguf --offline -c 8k --gpu-layers 0,8,all

# Use a bundled sizing template with no network. Try seven GPU cache requests.
python3 -I which-gguf-device.pyz unsloth/Inkling-2-Mini-GGUF --quant UD-IQ4_XS -c 32k --moe-cache-mib 0,1024,2048,3072,4096,5120,6144

# Read the current public build. Keep the experts of the first N blocks on CPU.
python3 -I which-gguf-device.pyz --hub unsloth/Inkling-2-Mini-GGUF:UD-IQ4_XS --n-cpu-moe 0..24 -c 32k
```

Add `--save example.json` to write a new report. Use `--json` for standard output. The two expert sweeps request all layers and turn off repacking. Use them separately. Inkling 2 Mini has 48 cache slots and 24 numbered expert blocks. The menu ends the `-ncmoe` sweep at the last main block with routed weights. It checks all 614 indexed MoE builds against the [routed inventory](../../data/moe-builds.csv). Dense layers before or between routed blocks still count.

## How much does a live check read?

The [reader](../../which_gguf_hub.py) requests public repository metadata and one bounded prefix per part. It pins the commit before reading the GGUF. For a small first shard it reads 24 bytes separately to detect a metadata-only part. The application reads in chunks up to 64 KiB and stops when the directory is complete. A prefix can contain some weight bytes. Network traffic may be higher due to buffering, redirects and metadata.

| Public build | Parts | Full bytes | GGUF bytes read by the application |
| --- | ---: | ---: | ---: |
| [SmolLM2 360M Q4_K_M](https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF) | 1 | 270,590,880 | 1,835,008 |
| [Muse Glimmer 1.5 30B IQ3_XXS](https://huggingface.co/magnitudedev/Muse-Glimmer-1.5-30B-GGUF) | 1 | 11,285,113,248 | 13,172,736 |
| [Inkling 2 Mini UD-IQ4_XS](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) | 1 | 15,733,756,512 | 11,993,088 |
| [Qwen4 35B UD-Q4_K_M](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | 2 | 35,184,587,040 | 11,075,584 |
| [Qwen3.8 Flash Next UD-Q3_K_XL](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) | 4 | 89,464,948,506 | 11,208,762 |

[Exact links, digests and 24 public-file plans](plans.json) are under `public`. Both Qwen examples started with a link to the last part. The Flash file keeps all its metadata in a first part without tensors. In these two software Vulkan examples the tested expert counts gave identical device weight totals. Check your own backend.

- **Limits.** Use public ungated model repositories, main or a full commit and standard filenames. The limits are 32 MiB for the first part, 1 MiB per additional part, 32 parts and 1 TiB overall. Headers above the limits, unusual directory layouts, missing shards, projectors and separate draft or lookup tables can be rejected. Some architectures need matching key and value formats.
- **Trust.** The checker sends no Hub credentials. It discards chat templates and tokenizer text and keeps tensor geometry and numeric model settings. An installed native executable processes these shapes. Only use sources you trust and keep llama.cpp up to date. A metadata check cannot establish that the model is safe.
- **Disk space.** Use a temporary filesystem that supports sparse files. The temporary files have a large apparent size. The five examples here used under 3 MiB each in allocated filesystem blocks. The checker removes its temporary directory on normal exit.

## Try a range of GPU layers

In 1.10, `--gpu-layers 0..45` runs 46 plans. [Nanbeige 4.3](../nanbeige/) shows why it can help to check one layer at a time. The first 23 requests moved the same tiny amount of weight data on our software device. Use `--no-repack` when comparing against that example. Repacking is normally on and can change memory use and speed.

## Verify the method locally

For each of [12 model files](../cache_study/choices-models.json) we checked the full SHA-256, stripped a prefix with the same reader and compared `llama-fit-params` on the complete file and on the temporary file. We used 8,192 tokens, Flash Attention, 512 batch tokens, 128 microbatch tokens and two CPU threads. The nine cache pairs use F16, Q8_0 and Q4_0 independently for keys and values.

All **432 pairs** had identical buffer labels, kinds and MiB values. That covers 108 CPU plans and 324 software Vulkan plans with zero, half or all layers requested. We saved each matching set of rows once under `models` in [plans.json](plans.json). This check covers small models we already had on disk. We did not compare the large public examples to complete downloads.

To repeat one comparison, download a trusted matching file and run the following from the source checkout. Each invocation compares both files locally. The script prints both tables and returns a nonzero exit code for a mismatch.

```sh
python3 -I tools/fit/verify.py ./SmolLM2-135M-Instruct-Q4_K_M.gguf > cpu.json
python3 -I tools/fit/verify.py ./SmolLM2-135M-Instruct-Q4_K_M.gguf --device Vulkan0 > gpu.json
```

Look for `equal` on each pair. A different build or backend can change `same_as_reference`. The two plans on your machine are the comparison that matters.

In 92 of 864 calls, b13638 exited before its JSON memory event arrived and the checker had to run it again. In five cases the checker used a final run that flushes the logger. It checked the context, layer request and printed allocation rows against the earlier output. The plain Host line alone can omit CPU_REPACK. The checker refuses to fill gaps with zeros.

### Why the checker retries

In [80 trials per binary](../nanbeige/checks.json), we used Nanbeige Q4_K_M, CPU, 131,072 tokens, F16 cache and repacking on. The official Linux b13638 binary delivered a complete JSON event 33 times. A local build of the same source delivered it 44 times. In a separate diagnostic build we called `common_log_flush(common_log_main())` just after [`common_fit_print`](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/tools/fit-params/fit-params.cpp#L71-L75). That build delivered all 80. The three variants rotated order on the same VM. Logging depends on timing, so the frequency may vary.

Every complete event reported 24,024 MiB for Host plus another 1,285 MiB for CPU_REPACK. Counting just the plain Host summary would miss that second buffer. The checker now retries a successful but incomplete print up to 32 calls in total, stopping after the first five if the two-second budget has elapsed. The final fallback checks a normal fit against the print. A failed process or a malformed event still stops the check.

We also saw the opposite problem. One of 1,080 Qwen3 0.6B CPU checks printed the same JSON event twice. We now accept two identical copies at the end of the output only when the device and Host rows match the plain print. Different events still fail. The [captured case](../nanbeige/checks.json) preserves the extra 204 MiB of repacked weights.

Using the unmodified official binary, 80 more Nanbeige checks through the updated reader each returned both rows in one to six calls. You do not need a custom build.

The code uses the [project license](../../LICENSE). See the [data terms](../../data/LICENSE.md) for measurements and the original repositories for model terms. This folder contains no model weights.
