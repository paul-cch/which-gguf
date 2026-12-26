# Can Nanbeige 4.3 3B run on a 4 GiB GPU?

The official **Q4_K_M** is the first file I’d check. Start at 16K context with Q5_1 for both keys and values. With all layers requested, our reference plan used **2,948 MiB** of device memory. At 24K the same settings used **3,478 MiB**. A physical GPU can use more. The reference left both large matrices in system RAM.

[Compare all four files](https://paul-cch.github.io/which-gguf/nanbeige/) · [Open the 16K example](https://paul-cch.github.io/which-gguf/nanbeige/#q=Q4_K_M&ctx=16384&kv=q5_1&ngl=45&vram=3.5&ram=7) · [Download the table](https://github.com/paul-cch/which-gguf/releases/download/v1.10.0/nanbeige-plans.csv) · [Offline calculator](https://github.com/paul-cch/which-gguf/releases/download/v1.10.0/nanbeige.html)

## Check the file on your GPU first

Install [hf gguf 1.10 or later](https://github.com/paul-cch/hf-gguf#install) and a [llama.cpp build for your device](https://github.com/ggml-org/llama.cpp/releases/tag/b13638). Run `llama-fit-params --list-devices`. A CPU build can only plan for CPU. Check that you trust the [file and publisher](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF/blob/fe50591c889c2beeb957f0bc39a9bec23783846f/Nanbeige4.3-3B-Q4_K_M.gguf). Use a folder without a `fit.json`.

```sh
hf gguf fit --hub https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF/blob/fe50591c889c2beeb957f0bc39a9bec23783846f/Nanbeige4.3-3B-Q4_K_M.gguf -c 16384 --kv q5_1 --gpu-layers 0..45 --no-repack --save fit.json
```

You can also download [which-gguf-device.pyz](https://github.com/paul-cch/which-gguf/releases/download/v1.10.0/which-gguf-device.pyz) and replace `hf gguf fit` with `python3 -I which-gguf-device.pyz`. Check the [release checksums](https://github.com/paul-cch/which-gguf/releases/download/v1.10.0/SHA256SUMS). Python 3.10 or later works.

The checker reads 3,997,696 bytes from the start of this file, including its 3,967,584-byte header. The last request includes a little weight data. It removes tokenizer content and creates a temporary sparse sizing file. See [what the header check can verify](../fit/README.md).

1. Open `fit.json` in the [calculator](https://paul-cch.github.io/which-gguf/nanbeige/#local). It checks the pinned file identity and layer requests. The report stays in the tab. For unified memory, multiple devices, a local GGUF or a different revision, use the [general reader](https://paul-cch.github.io/which-gguf/device/).
2. Enter what you can spare after the OS, other apps and runtime overhead. The 4 GiB example leaves 512 MiB aside for the display and runtime. You might need more.
3. Try a shorter context or `--no-kv-offload` if the plan exceeds your VRAM budget. The latter also changes where attention runs. Compare speed on your hardware before settling on a split.
4. After downloading, use **Already downloaded** for a command with the selected layer request. The command turns fitting off, so check the startup log and leave room for peaks.

## How much difference does the cache make?

Each row uses the same 2.79 GB Q4_K_M file. The planner requested all 45 layers, including output. Figures are MiB, rounded down separately. A device with 4 GiB has 4,096 MiB before the display, driver and runtime take their share.

| Keys / values | Cache location | VRAM at 16K | RAM at 16K | VRAM at 24K | RAM at 24K |
| --- | --- | ---: | ---: | ---: | ---: |
| F16 / F16 | Device | 4,705 | 882 | 6,115 | 882 |
| Q8_0 / Q8_0 | Device | 3,388 | 882 | 4,138 | 882 |
| Q5_1 / Q5_1 | Device | 2,948 | 882 | 3,478 | 882 |
| Q5_1 / Q5_1 | System RAM | 1,901 | 1,942 | 1,915 | 2,470 |

[Nanbeige recommends F16 by default](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF/blob/fe50591c889c2beeb957f0bc39a9bec23783846f/README.md#L170-L181) and Q8_0 for broader support with compressed caches. The trained targets are Q5_1 on both sides for Q4_K_M, Q8_0 keys with Q5_1 values for Q6_K, and Q8_0 on both sides for Q8_0. These measurements cover allocation. Different cache formats may change the answers.

## Why the first 23 requests look unusual

[The 22 physical blocks run twice](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/src/models/nanbeige.cpp#L13-L32). Both passes [reuse the same weights](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/src/models/nanbeige.cpp#L70-L78). They need separate key and value caches. [llama.cpp counts from the output end](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/src/llama-model.cpp#L1971-L1996).

In this software Vulkan build, requests 1 through 23 put just 12 KiB of output normalization weights on the device. That shows up as zero in the whole-MiB log. With the cache on the GPU, request 23 also put half the context bytes there. [At 24](https://paul-cch.github.io/which-gguf/nanbeige/#q=Q4_K_M&ctx=16384&kv=q5_1&ngl=24), the first transformer block brought the device weight total to 84.94 MiB. At 45, all 22 blocks and 44 cache slots were on the device.

Mesa lavapipe reported a 128 MiB storage buffer limit. The Q4_K_M embedding and output tensors each occupy 399.29 MiB. Together they account for the 798.57 MiB of weights left in RAM at 45. Your GPU might also take the output matrix. This is one reason the same `-ngl` value can produce a different memory split.

## Why 128K needs 22 GiB of F16 cache

Each token keeps 8 heads × 128 elements for each of the 44 key and value slots. F16 uses two bytes per element. That gives 180,224 bytes per token, or exactly 22 GiB at 131,072 tokens. A 512K context needs 88 GiB for these buffers alone.

For each group of 32 elements, Q8_0 takes 34 bytes and Q5_1 takes 24. With both sides compressed, b13638 also [allocates two F32 rotation matrices per layer](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/src/llama-kv-cache.cpp#L395-L503). The 128 × 128 and 64 × 64 matrices add 3.4375 MiB over 44 layers. That explains why 1,056 MiB of Q5_1 payload at 16K appears as 1,059 MiB of context buffers. The [verifier](verify.py) reconstructs those figures for every setting.

## Reproduce the checks

These are Linux x86-64 allocation plans in [llama.cpp b13638](https://github.com/ggml-org/llama.cpp/tree/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4). The settings were one sequence, Flash Attention on, batch 512, microbatch 128, two threads, CPU repacking off, with no draft or projector. We did not load the full weights or test inference. The CPU and Vulkan builds use the same source revision.

The CLI digest in [checks.json](checks.json) identifies the [v1.10.0 reader](https://github.com/paul-cch/which-gguf/blob/v1.10.0/which_gguf_device.py) used for these tests.

The [4,690 plans](../../docs/nanbeige/plans.js) include 90 CPU plans at nine context lengths and 4,600 software Vulkan plans at five lengths, two placements and all 46 layer requests. Both cover ten combinations of file and cache. We measured the same six byte counts with [plan.cpp](plan.cpp) and the [llama-server memory worker](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/tools/server/server.cpp#L544-L576). They share the same underlying llama.cpp routines. All counts agreed. We also [checked five full ranges](checks.json) against `llama-fit-params` at whole-MiB precision.

With CPU repacking on, the same planner can report a separate `CPU_REPACK` buffer. In a 128K test the plain Host summary missed 1,285 MiB. [See the logging trials and retry behavior](../fit/README.md#why-the-checker-retries).

Run these from a checkout of [v1.10.0](https://github.com/paul-cch/which-gguf/tree/v1.10.0). The offline checks need Python 3.10+ and Node.js 22+.

```sh
python3 -IB tools/nanbeige/verify.py --csv nanbeige-plans.csv
node --test tests/nanbeige.test.js
python3 -IB tools/nanbeige/bundle.py nanbeige.html
```

To rerun the plans, use a C++17 compiler and matching llama.cpp libraries. This example uses the software Vulkan reference. We used Mesa lavapipe `23.2.1-1ubuntu3.1~22.04.4`. Adjust the ICD path to match your system. The replay reads the pinned GGUF prefix from the Hub and makes a temporary sizing file. Only use trusted files and binaries.

```sh
work=$(mktemp -d)
git clone --branch b13638 --depth 1 https://github.com/ggml-org/llama.cpp.git "$work/llama"
curl -fL https://github.com/ggml-org/llama.cpp/releases/download/b13638/llama-b13638-bin-ubuntu-vulkan-x64.tar.gz -o "$work/build.tar.gz"
echo "e5cccb60b9e434a8a45cd838684c584ea2aa761d6d855e194241283645d9095d  $work/build.tar.gz" | sha256sum -c -
mkdir "$work/bin"
tar -xzf "$work/build.tar.gz" --strip-components=1 -C "$work/bin"
export LD_LIBRARY_PATH="$work/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json
export GGML_VK_VISIBLE_DEVICES=0 GGML_VK_DISABLE_COOPMAT=1 GGML_VK_DISABLE_COOPMAT2=1 LP_NUM_THREADS=1
c++ -O2 -std=c++17 tools/nanbeige/plan.cpp -I"$work/llama/include" -I"$work/llama/common" -I"$work/llama/ggml/include" \
  -L"$work/bin" -lllama-common -lllama -lggml -lggml-base -o "$work/plan"
python3 -IB tools/nanbeige/verify.py --plan "$work/plan" --libdir "$work/bin" --replay Vulkan0 --quant Q4_K_M --first 23 --last 24
```

Omit `--first` and `--last` for all 46 requests. Repeat for Q6_K, Q8_0 and BF16. For CPU, use the [CPU archive](https://github.com/ggml-org/llama.cpp/releases/download/b13638/llama-b13638-bin-ubuntu-x64.tar.gz) with SHA-256 `62c807f09f4450e346cbd288115e13950ff49f4ff8ad6bf86650ed4eb7aa09e4` in a fresh directory, rebuild the helper with its libraries and pass `--replay none`. The verifier returns a nonzero exit code for a different plan. A difference on another backend may be legitimate.

The [data license](../../data/LICENSE.md) covers our original numerical tables. Code is [MIT](../../LICENSE). [Nanbeige](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF) publishes the original GGUFs under Apache 2.0.
