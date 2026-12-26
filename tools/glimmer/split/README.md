# Glimmer 30B on a small GPU

On a 4 GiB graphics card with 512 MiB kept free, **one more layer can put the plan over budget**. At 8K with a Q4_0 cache, `-ngl 27` needed 3,502 MiB on software Vulkan. `-ngl 28` needed 3,623 MiB. The budget was 3,584 MiB.

[Check your own split](https://paul-cch.github.io/which-gguf/glimmer-8gb/) · [Save the calculator offline](https://github.com/paul-cch/which-gguf/releases/download/glimmer-split-v1.0.0/glimmer-split.html) · [Get the 1,320 plans](https://github.com/paul-cch/which-gguf/releases/download/glimmer-split-v1.0.0/glimmer-plans.csv)

[![At 27 requested layers the GPU plan uses 3,502 MiB and the host uses 4,604 MiB.](../../../docs/glimmer-8gb/preview.png)](https://paul-cch.github.io/which-gguf/glimmer-8gb/)

These examples use [verycoololiver’s 8.05 GB text GGUF](https://huggingface.co/verycoololiver/Muse-Glimmer-1.5-30B-8GB-GGUF/blob/69a72d12102017b864d27112770d209a0bff0f0a/muse-glimmer-1.5-30b-true8gb-gptq.gguf) of [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B). They show llama.cpp’s allocation plans on a Linux CPU with Mesa llvmpipe. A real graphics card can assign different tensors to the GPU. We didn’t test generation speed, answer quality or peak memory on this file.

## Check your GPU

You need Python 3.10 or later, a filesystem that supports sparse files and a build of [llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/b13710) with `llama-fit-params` for your backend. We tested the official Linux x86-64 Vulkan build b13710. These instructions use a POSIX shell and assume your card has separate VRAM.

1. Review [fit.py](fit.py) and [the shared file and log helpers](../../../which_gguf_device.py). Download [glimmer-fit.pyz](https://github.com/paul-cch/which-gguf/releases/download/glimmer-split-v1.0.0/glimmer-fit.pyz) and [SHA256SUMS](https://github.com/paul-cch/which-gguf/releases/download/glimmer-split-v1.0.0/SHA256SUMS) to an empty folder.
2. Run the following in that folder. Replace `Vulkan0` with the name printed for your device, such as `CUDA0`. The checker uses only local files.

```sh
sha256sum --check --ignore-missing SHA256SUMS
llama-fit-params --list-devices
python3 -I glimmer-fit.pyz --device Vulkan0 -c 8K --kv q4_0 --json > glimmer.json
```

3. [Open glimmer.json in your browser](https://paul-cch.github.io/which-gguf/glimmer-8gb/#local). Enter your total VRAM, RAM and the space to keep free. You can also use the [single HTML file](https://github.com/paul-cch/which-gguf/releases/download/glimmer-split-v1.0.0/glimmer-split.html) with the network disconnected. File contents stay in the tab.
4. Check the placement, then copy the download and server commands. The server command fixes the placement. If you have less free memory than planned, select fewer GPU layers or move more feed-forward weights into RAM first.

A scan makes 110 separate planner calls, so it can take a while. To compare three settings in your terminal, omit `--json` and pass `--only`.

```sh
python3 -I glimmer-fit.pyz --device Vulkan0 -c 8K --kv q4_0 --only layers:27,ffn:33,card:4
```

Each report covers **one** window (8K, 16K, 32K or 64K) and **one** cache type (`q4_0`, `q8_0` or `f16`) for both keys and values. The viewer uses only the placements in your report while it’s open. Use **Save table as CSV** or **Save PNG** to share a local result. **Copy link** is available for the software examples only.

## Which setting should I try?

We reserved 512 MiB of VRAM and 2,048 MiB of an 8 GiB host. Each row uses the same GGUF. The links restore the budgets and placement.

| Card | Window and KV | Placement | GPU MiB | RAM MiB |
| --- | --- | --- | ---: | ---: |
| 4 GiB | 8K Q4_0 | [`-ngl 27`](https://paul-cch.github.io/which-gguf/glimmer-8gb/#pick=layers:27) | 3,502 | 4,604 |
| 4 GiB | 8K Q4_0 | [`-ngl all --n-cpu-ffn 33`](https://paul-cch.github.io/which-gguf/glimmer-8gb/#pick=ffn:33) | 3,514 | 4,594 |
| 4 GiB | 16K F16 | [`-ngl 26`](https://paul-cch.github.io/which-gguf/glimmer-8gb/#ctx=16384&kv=f16&pick=layers:26) | 3,506 | 4,839 |
| 6 GiB | 8K Q4_0 | [`-ngl 44`](https://paul-cch.github.io/which-gguf/glimmer-8gb/#vram=6&pick=layers:44) | 5,607 | 2,500 |
| 6 GiB | 8K Q4_0 | [`-ngl all --n-cpu-ffn 12`](https://paul-cch.github.io/which-gguf/glimmer-8gb/#vram=6&pick=ffn:12) | 5,572 | 2,535 |
| 8 GiB | 16K F16 | [`-ngl all`](https://paul-cch.github.io/which-gguf/glimmer-8gb/#vram=8&ctx=16384&kv=f16&pick=layers:all) | 6,931 | 1,312 |

**GPU layers.** `-ngl` sets a limit. On this file the output counts as one layer. The verbose planner log for `-ngl 27` reported `offloading 26 repeating layers to GPU` and `offloading output layer to GPU`. Even with `-ngl all` we saw 1,102 MiB of weights in RAM on this backend.

**Feed-forward weights.** [`--n-cpu-ffn N`](https://github.com/ggml-org/llama.cpp/blob/5090ef2882aa8c665218b633b840ef48afd186c0/common/arg.cpp#L2891-L2899) keeps the first N blocks’ dense feed-forward weights on the CPU. At 8K, `--n-cpu-ffn 33` left all 57 MiB of the Q4_0 cache on the GPU. With `-ngl 27`, the planner put 29 MiB on the GPU and 28 MiB in RAM. Allocations alone can’t tell you which will run faster.

**Automatic choice.** Within both budgets, we favor the layer or feed-forward setting with the most GPU weight MiB. Ties favor lower host memory and then lower device memory. If only a model card setting fits, we show that. If none fit, we show the smallest proportional overrun across both pools and hide the server command. The displayed totals are the planner’s truncated MiB. We require one extra MiB on both sides for rounding. Leave separate room for runtime overhead.

## Why did the model card command fail?

The [three examples at the tested revision](https://huggingface.co/verycoololiver/Muse-Glimmer-1.5-30B-8GB-GGUF/blob/69a72d12102017b864d27112770d209a0bff0f0a/README.md#quick-start) include separate sliding-window cache flags. We ran each through `llama-server --offline … --version` with both flags, each one on its own and neither. b13710 rejected `--cache-type-k-swa` and `--cache-type-v-swa` separately. All three commands passed argument parsing once we removed both. Our examples use one cache format throughout. [Cache precision can change answers](https://paul-cch.github.io/which-gguf/kv-choices/).

Two examples also repeat `-ot`. The [parser warns about repeated arguments](https://github.com/ggml-org/llama.cpp/blob/5090ef2882aa8c665218b633b840ef48afd186c0/common/arg.cpp#L895-L901). In a controlled test, moving block 0’s feed-forward weights left 6,424 MiB of GPU weights. Moving block 1’s alone left 6,459 MiB. Both rules together left 6,322 MiB in either order. One comma-separated argument gave the same result and avoided the warning.

Our **model card** rows combine the embedding rule with the original middle-block rules, use local text weights, disable automatic fitting and repacking, and use the same batch, thread and cache settings as the rest of the table. The 4 GB adaptation put 4,375 MiB on the GPU at 8K with Q4_0. The simpler `-ngl 27` saved 873 MiB on this backend. No projector is included. For image inputs, [compare projector sizes and 100 chart answers](https://paul-cch.github.io/which-gguf/muse-glimmer/?a=q8&b=bf16#answers).

## Reproduce the plans

Run the following from the root of [the tagged source](https://github.com/paul-cch/which-gguf/tree/glimmer-split-v1.0.0). The layout, CSV, Python files and HTML sources are checked in. The build uses only Python’s standard library.

```sh
python3 -I tools/glimmer/split/bundle.py checker glimmer-fit.pyz
python3 -I tools/glimmer/split/bundle.py offline glimmer-split.html
python3 -I tools/glimmer/split/publish.py
python3 -I tests/test_glimmer_split.py
node --test tests/glimmer-split.test.js
```

The first two commands create new files. The third checks all memory columns and regenerates the browser data in memory. To compare your own b13710 Vulkan results with every published value, use the same release and backend. Differences are expected on another device or driver.

```sh
mkdir glimmer-results
for ctx in 8 16 32 64
do
  for kv in q4_0 q8_0 f16
  do
    python3 -I glimmer-fit.pyz --device Vulkan0 -c "$ctx"K --kv "$kv" --json > "glimmer-results/$ctx-$kv.json" || exit 1
  done
done
python3 -I tools/glimmer/split/publish.py glimmer-results/*.json
```

We used [the official Linux x86-64 Vulkan archive](https://github.com/ggml-org/llama.cpp/releases/tag/b13710), SHA-256 `1dd42dd0b69bb98b264485ddcdd2b4c800de9323a975dc24252cf1055b9cc411`, Mesa llvmpipe, one worker for software Vulkan and cooperative matrices disabled. The fixed arguments are `--fit off -b 256 -ub 256 -t 2 -tb 2 -fa on --no-repack` with one sequence. The table covers 54 layer requests, 53 feed-forward counts and three adapted rules. `--n-cpu-ffn 0` is a control for `-ngl all`. The two gave identical allocations at all 12 settings. All 20 placements repeated from our pilot agreed too.

[The layout](../../../data/glimmer-8gb/layout.bin) retains shape and allocation metadata. [The header reader](../../../which_gguf_hub.py) read a 13,172,736-byte prefix and kept 58,912 bytes for sizing. The checker writes them to a temporary sparse file and leaves holes for 8,035,595,776 bytes of tensor data. It removes the temporary file when it exits. Never use a sizing file for inference.

The Hub lists the original 8,048,719,488-byte GGUF as SHA-256 `99db661508e49ec7678f360c60a3182c314bd2d796bfbb61c6d107652e0be70f`. This is the publisher’s file identity. We didn’t download the full GGUF to compute that checksum. [Data and attribution](../../../data/LICENSE.md) · [Code license](../../../LICENSE)
