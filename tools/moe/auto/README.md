# What did `--moe-cache-fit` choose?

**Check the host row even if llama.cpp says the model fits.** On an 8K Inkling 2 Mini test, the fitter accepted the initial device allocation and skipped the cache. The plan still had 14,216 MiB of weights in RAM. Starting with `--cpu-moe` let the fitter select a cache.

[Read a log or try the example](https://paul-cch.github.io/which-gguf/moe/auto/) · [Get the offline reader and Linux kit](https://github.com/paul-cch/which-gguf/releases/tag/moe-auto-v1.0.0) · [See the data](../../../data/moe-auto/)

[![Inkling at 8K requested a 1,199 MiB expert cache. The device plan grew by 1,407 MiB and the microbatch doubled.](../../../docs/moe/auto/preview.png)](https://paul-cch.github.io/which-gguf/moe/auto/#example=inkling&ctx=8192)

## Already running llama-server?

Add `--moe-cache-fit --log-jsonl` to your usual command in [llama.cpp b13638](https://github.com/ggml-org/llama.cpp/releases/tag/b13638). Save the startup output. Open the log locally in the reader or paste the `common_moe_cache_fit` lines. Include the final “same as” line or the message explaining why it skipped the cache. One launch per file, up to 5 MiB. The reader can also handle plain text.

The last complete memory table after the decision shows the buffers reported by the server. An incomplete final table leaves the totals blank. Earlier tables can belong to trials the fitter rejected. Logs can contain paths, prompts and credentials. Keep them private. You can export the numbers alone to CSV.

## Install

To preview a plan **without downloading the model**, use the Linux x86-64 kit. It covers 614 MoE builds in 46 repositories. It needs Python 3.10 or later with LZMA, a sparse temporary filesystem and a compatible driver. I tested Mesa lavapipe on a Linux CPU. I checked the CUDA archives but haven’t tested a physical GPU or CUDA compute.

Use a new folder. Download the [4.82 MB kit](https://github.com/paul-cch/which-gguf/releases/download/moe-auto-v1.0.0/expert-cache-linux-x64.tar.gz) and **one** official b13638 runtime. This Bash example uses Vulkan. For CUDA, set `backend` to `cuda-12.8` or `cuda-13.5` before running the block and use the matching driver and runtime libraries.

```bash
(
  set -eu
  backend=vulkan
  case "$backend" in
    vulkan)    sum=e5cccb60b9e434a8a45cd838684c584ea2aa761d6d855e194241283645d9095d ;;
    cuda-12.8) sum=731fc12e9d2a0ec4e093776199873b2fab71f63f67a8da2c449eb01be0be9d3f ;;
    cuda-13.5) sum=bbb91d03620b3ebf75b773f80f3560d4d67707fba476d811e0eac8d68ce5d8f5 ;;
    *) exit 2 ;;
  esac
  kit=expert-cache-linux-x64.tar.gz
  runtime=llama-b13638-bin-ubuntu-$backend-x64.tar.gz
  curl -fLO "https://github.com/paul-cch/which-gguf/releases/download/moe-auto-v1.0.0/$kit"
  curl -fLO "https://github.com/ggml-org/llama.cpp/releases/download/b13638/$runtime"
  echo "3fec35d9bf420c1b307d33c7b5afcd89223840cd38742cdde90371f3e517720f  $kit" | sha256sum -c -
  echo "$sum  $runtime" | sha256sum -c -
  tar -xzf "$kit"
  tar -xzf "$runtime"
  cd expert-cache
  sha256sum -c SHA256SUMS
  ../llama-b13638/llama-server --list-devices
)
```

Use the device name from the list, for example `CUDA0` or `Vulkan0`. If you see `llvmpipe`, the Vulkan driver runs on your CPU. From the same parent folder, run this example once with a fresh output name.

```bash
cd expert-cache
python3 -IB auto.py --list | grep Inkling
(set -C && python3 -IB auto.py unsloth/Inkling-2-Mini-GGUF:UD-IQ4_XS \
  --bin ../llama-b13638 --device Vulkan0 --cpu-moe \
  -c 8K,32K,64K --kv q8_0 --reserve 1024 --json > fit.json)
```

[Open fit.json](https://paul-cch.github.io/which-gguf/moe/auto/#start) or omit `--json > fit.json` for a text table. [More options](USAGE.md) include mixed KV formats, CPU threads, placement and a fixed microbatch. The CLI uses the standard library. It checks the hashes of 19 runtime libraries from [one of three official builds](libraries.json). Use trusted directories and drivers. Older distributions may lack the required glibc or libstdc++ symbols, particularly with the CUDA builds.

## How to read an estimate

I ran [Inkling 2 Mini UD-IQ4_XS](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) on software Vulkan with Q8 keys and values, experts on CPU and a **256 MiB reserve**. The download example above leaves a larger margin. Each row is a separate fit. All memory columns are in MiB.

| Context | Cache request | Microbatch | Device before | Device after | Host after |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8K | 1,199 | 512 → 1,024 | 1,221 | 2,628 | 15,801 |
| 32K | 932 | 512 → 512 | 1,701 | 2,550 | 15,009 |
| 64K | 379 | 512 → 1,024 | 2,341 | 2,664 | 15,801 |

The context buffer already includes the expert cache. The total can change by more or less than the request because the fitter can also change the microbatch and the cache allocates complete expert slots. On integrated GPUs both sets of buffers may need to fit in one pool.

Each plan requests one server slot, Flash Attention, `-ngl all --no-repack --fit off` and two CPU threads by default. `--fit off` disables a separate placement pass. The reader shows the matching settings for your server. Supply the actual GGUF and its companion files yourself. No draft model, MTP context or vision projector is included. Free memory can change between the preview and launch. Check the real server before relying on the estimate.

## Rounding

The fitter chooses a cache size in **bytes**. The [“same as” line](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/common/common.cpp#L1741-L1745) drops the fraction of a MiB. The [manual flag](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/common/arg.cpp#L2862-L2869) takes whole MiB. At a [slot boundary](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/src/llama-moe-cache.cpp#L1383-L1405) even a small reduction can change the plan.

I tested 614 builds once each with an 8,192-token context and the same software Vulkan settings. The fitter chose a cache for 482. I replayed each of those plans twice, changing only the byte budget. All 482 exact requests reproduced the selected buffers. **73** rounded requests changed the device context buffer. In **three** of those cases, both totals still printed the same number of whole MiB for that column.

| Build | Request in bytes | Printed MiB | Reduction in device context |
| --- | ---: | ---: | ---: |
| [Qwen3-VL 30B Q8_0](https://paul-cch.github.io/which-gguf/moe/auto/#plan=Qwen%2FQwen3-VL-30B-A3B-Instruct-GGUF%3AQ8_0) | 1,143,099,392 | 1,090 | 4.78 MiB |
| [LFM2.5 8B UD-Q8_K_XL](https://paul-cch.github.io/which-gguf/moe/auto/#plan=unsloth%2FLFM2.5-8B-A1B-GGUF%3AUD-Q8_K_XL) | 1,900,009,600 | 1,811 | 11.16 MiB |

The second row was the largest difference. Your result will depend on the file, placement, driver and available memory. I didn’t measure an effect on generation speed. For speed, [compare reports on real hardware](https://paul-cch.github.io/which-gguf/moe/auto/#reports) or [measure your own setup](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/docs/moe-cache.md).

## How I checked

1. **Server vs standalone planner.** In b13638, [llama-fit-params](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/tools/fit-params/fit-params.cpp) accepts `--moe-cache-fit` but skips [the automatic selection used by the server](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/common/common.cpp#L1795). Its output with the flag matched the initial plan for all 614 builds, by component in whole MiB. With explicit cache settings it matched all 482 rounded replays.
2. **Live server.** I started the official server on a local Unix socket with a small synthetic zero-weight model. All eight starts returned HTTP 200 on `/health`. The kit matched all 20 internal trial tables in whole MiB and the automatic decisions. After startup, device totals were 0–4 MiB below the plan. [See the tables](../../../data/moe-auto/server-checks.json). These are allocation checks. I didn’t generate text or measure peak memory.
3. **Runtime.** The helper calls the server argument parser, `common_fit_measure` and `common_moe_cache_fit` from b13638. It creates temporary sparse files with tensor shapes, offsets and placeholder vocabulary data. A traced Inkling run opened only the sizing GGUF and used no internet sockets. The other models use the same path.

## Reproduce

From the root of the [tagged source](https://github.com/paul-cch/which-gguf/tree/moe-auto-v1.0.0), set `base` to the parent of the two extracted folders. Use a clean [llama.cpp checkout at b13638](https://github.com/ggml-org/llama.cpp/tree/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4) for `src`. Building needs a C++17 compiler, Git and GNU binutils. I used GCC 11.4 on x86-64 Linux. Use a new output directory.

```bash
base=/path/to/downloads
src=/path/to/llama.cpp
kit="$base/expert-cache"
bin="$base/llama-b13638"
t=tools/moe/auto
out=$(mktemp -d)
bash "$t/build.sh" "$src" "$bin" "$out/expert-plan"
python3 -IB "$t/bundle.py" "$out/expert-plan" "$out/expert-cache-linux-x64.tar.gz"
python3 -IB "$t/page.py" --offline "$out/expert-cache.html"
node --test tests/auto-cache.test.js
```

For the optional server test, use the official Vulkan build, a Python environment with the dependencies from [gguf-py](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/gguf-py/pyproject.toml) and the Mesa lavapipe ICD on your machine. Check that `Vulkan0` names the software device. The fixture takes 39.5 MB. No model download is needed.

```bash
export VK_ICD_FILENAMES=/path/to/lvp_icd.x86_64.json
export GGML_VK_VISIBLE_DEVICES=0 LP_NUM_THREADS=2
export GGML_VK_DISABLE_COOPMAT=1 GGML_VK_DISABLE_COOPMAT2=1
"$bin/llama-server" --list-devices
python3 -IB "$t/fixture.py" "$src" "$out/tiny.gguf"
python3 -IB "$t/compare.py" "$kit" "$bin" "$out/tiny.gguf" > "$out/checks.json"
```

To repeat the 614-build study, continue in the same shell. Omit `--all` to try one build per architecture. The study compares each plan with its own replay. A different amount of free memory will change the sample.

```bash
bash "$t/build.sh" "$src" "$bin" "$out/round" round
python3 -IB "$t/sweep.py" "$kit" "$bin" "$out/results" --all
python3 -IB "$t/round.py" "$kit" "$bin" "$out/round" "$out/results" "$out/controls"
python3 -IB "$t/summary.py" "$out/results" "$out/controls" "$out/plans.csv"
```

[Column definitions and limits](../../../data/moe-auto/) · [Manual cache sizes](../) · [Replay expert traffic](../replay/)
