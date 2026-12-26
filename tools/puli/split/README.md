# How much of Loyal Puli fits on my GPU?

**If you want the smaller stock llama.cpp Q4 for Puli 1.5, pick [Loyal’s 16.94 GB file](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B-GGUF/blob/1942c4667ec1ac4ba2c64513739f3b99390ab983/Loyal-Puli-1.5-30B-Q4_K_M.gguf).** Our 19.25 GB conversion has the same filename. Keep the two downloads in separate folders. [Identify your file](https://paul-cch.github.io/which-gguf/loyal-puli-1-5/) by size and the first 64 KiB.

[Compare six files in your browser](https://paul-cch.github.io/which-gguf/loyal-puli-1-5/split/) · [Offline viewer](https://github.com/paul-cch/which-gguf/releases/download/puli-split-v1.0.0/puli-split.html) · [Results and checksums](https://github.com/paul-cch/which-gguf/releases/tag/puli-split-v1.0.0)

![With 11 GiB of VRAM and 13 GiB of RAM available, the largest GPU layer request within budget was 39 for Loyal’s Q4 and 36 for ours. These estimates use software Vulkan, 32K context and F16 cache.](../../../docs/loyal-puli-1-5/split/puli-split.png)

## Check the split on your own machine

Get [puli-fit.pyz](https://github.com/paul-cch/which-gguf/releases/download/puli-split-v1.0.0/puli-fit.pyz) (96 KB). It contains six sizing templates and Python code. You need Python 3.10+, a temporary directory on a filesystem that supports sparse files and a build of [llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/b13638) for your hardware with `llama-fit-params` on your PATH. We tested on Linux with b13638. The check runs locally without downloading weights.

For a 12 GiB card and 16 GiB of system RAM, try leaving 1 GiB and 3 GiB free respectively. Adjust for other apps. In a directory without a `puli.json` file, run

```sh
llama-fit-params --list-devices
python3 -I puli-fit.pyz --ram 13 --vram 11 --save puli.json
```

This checks both Puli 1.5 Q4 files at 32K with an F16 KV cache. It calls the planner 54 times per file. Allow a few minutes. The command reports the largest layer request within the limits for each file. [Open puli.json](https://paul-cch.github.io/which-gguf/loyal-puli-1-5/split/#local) to change the budgets, inspect all the settings and get a pinned download and server command. The report stays in your tab. The viewer uses its own file catalog and ignores any commands in the JSON.

- With several GPUs, add `--device CUDA0` or another name from the list. The checker uses one device.
- With shared memory, replace both limits with `--unified 20` for a 20 GiB usable budget.
- For automatic limits, replace both limits with `--pick`. The checker reserves 10% or 1 GiB of available memory, whichever is larger. It assumes shared memory and also checks the device limit. On a discrete card, explicit limits can fit more of the model. Automatic RAM detection outside Linux requires psutil. The JSON omits free memory and budgets, so enter your usable limits when you open it.
- To use a CPU alone, pass `--device none --ram 24` in place of the two limits. This runs one plan per file. A GPU build at `-ngl 0` can still reserve device buffers.
- Use `-c 8k --kv q8_0` to change context and cache. The checker accepts powers of two from 2K to 128K, with `f16`, `q8_0` or `q4_0` for both keys and values.

Use `--models all` for all six files or choose one ID. The [catalog](models.json) lists the exact revisions, files and SHA-256 digests.

| ID | Publisher and file | Size | GPU request | Device MiB | RAM MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| `loyal-q4` | Loyal 1.5 Q4_K_M | 16.94 GB | 39 | 11,086 | 5,899 |
| `which-15` | Which GGUF? 1.5 Q4_K_M | 19.25 GB | 36 | 10,983 | 8,093 |
| `which-10` | Which GGUF? 1.0 Q4_K_M | 19.25 GB | 36 | 10,983 | 8,093 |
| `loyal-q5` | Loyal 1.5 Q5_K_M | 19.81 GB | 33 | 10,994 | 8,750 |
| `loyal-q6` | Loyal 1.5 Q6_K | 22.87 GB | 29 | 11,042 | 11,530 |
| `loyal-q8` | Loyal 1.5 Q8_0 | 29.61 GB | No fit | 5,021 | 23,839 |

The table shows **software Vulkan estimates** with the example limits above. Q8_0 shows the closest miss at 53. On our driver, even with all layers requested, 23,734 MiB of Q8_0 weights stayed on the host. Your backend can place them differently. These numbers tell you about buffers. We haven’t measured GPU inference speed, peak memory or the relative quality of the two Q4 files.

If no setting fits, the checker still writes the report and exits with status 3. It minimizes the combined shortfall and breaks ties in favor of a larger request. For status 1 or 2, check `--help`, the binary (`--binary PATH`), device name, temporary filesystem and output path. Use a new filename for each report. If the device rejects a cache type, try F16 with a shorter context. Check free memory again before starting the server.

## What changes between the Q4 files?

[Both 1.5 files](https://paul-cch.github.io/which-gguf/loyal-puli-1-5/split/#difference) have 731 tensor names and shapes in common. The formats differ for 288 tensors. Our conversion uses Q8_0 for attention, embeddings and output. Those tensors add 3,201,812,224 bytes compared with Loyal’s mix of Q4_K and Q6_K. We use Q4_K for all feed-forward down projections. Loyal uses Q6_K for 26 of them. That saves our file 890,892,288 bytes. Our header is 13,472 bytes shorter. The net file difference is **2,310,906,464 bytes**.

The [layout comparison](../../../data/puli-layouts.json) records the changes by tensor family. Type codes 8, 12 and 14 mean Q8_0, Q4_K and Q6_K. We compared the header directories. Matching shapes and formats cannot establish equal weights.

### Why some tensors stay in RAM

The [loader](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/src/llama-model.cpp#L1971-L2004) counts the output layer in the request and keeps the input embeddings on the host. On our driver the [Vulkan storage buffer range](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/ggml/src/ggml-vulkan/ggml-vulkan.cpp#L20118-L20148) was 134,217,728 bytes. Each of the 156 Q8_0 feed-forward tensors uses 141,213,696 bytes. Together with the input and output weights they total 24,887,103,488 bytes. That matches the Q8_0 host model allocation at `-ngl 53`. The planner’s verbose log reported 158 tensors outside their preferred buffers. The other five files had two each.

### Reproduce the plans

Each request uses one sequence, Flash Attention, 512 batch tokens, 128 microbatch tokens, two threads, the default sliding window and repacking off. The checker uses a sparse file for each model, one at a time. It keeps shapes, formats and sizes while replacing text metadata and omitting weights. We checked 87 combinations twice with `llama-fit-params`, once with full headers and once with the sizing templates. All model, context, compute and total columns matched the corresponding plan in whole MiB. The checker allows 1 MiB per allocation row for rounding.

From the root of this checkout, build the checker and viewer with the Python standard library. To check the viewer data, download [puli-split.csv](https://github.com/paul-cch/which-gguf/releases/download/puli-split-v1.0.0/puli-split.csv) to the current directory and run

```sh
python3 -IB tools/puli/split/bundle.py puli-fit.pyz
python3 -IB tools/puli/split/offline.py puli-split.html
python3 -IB tools/puli/split/results.py --csv puli-split.csv --js puli-plans.js
cmp puli-plans.js docs/loyal-puli-1-5/split/plans.js
node --test tests/puli-split.test.js
```

For a fresh measurement, follow the [Linux Vulkan setup](../../coding_gpu/README.md#reproduce-the-release) through the compile step for `split.cpp`. Use the same shell and run

```sh
python3 -IB tools/puli/split/results.py --split "$work/split" --libdir "$work/bin" --csv again.csv
cmp again.csv puli-split.csv
```

On our setup both runs produced identical bytes across 6,804 plans. Different drivers and builds can change the results. The two Which GGUF? conversions have identical allocations here. They are separate models. Loyal’s [7.60 GB TQ1_G file](../ternary/) needs a patched build and has a separate CPU guide.

Powered by Loyal Puli 1.5 by [Loyal](https://loyal.ai). Our conversions are based on [Loyal Puli 1.5](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B) and [Loyal Puli 30B](https://huggingface.co/LoyalAI/Loyal-Puli-30B) by [Loyal](https://loyal.ai). Read the applicable model license and usage policy before use. The [data license](../../../data/LICENSE.md) covers our original numerical tables. The [MIT license](../../../LICENSE) covers the checker and viewer.
