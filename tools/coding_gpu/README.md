# Which coding model fits my GPU?

[Try the GPU planner](https://paul-cch.github.io/which-gguf/coding-models/split/) · [Check a KV cache log](https://paul-cch.github.io/which-gguf/coding-models/cache/) · [Compare CPU plans and scores](https://paul-cch.github.io/which-gguf/coding-models/) · [Download the offline tools](https://github.com/paul-cch/which-gguf/releases/tag/coding-fit-v1.2.0)

**Will moving the cache to RAM help?** On [Nanbeige 4.3 3B Q8_0 at 32K](https://paul-cch.github.io/which-gguf/coding-models/split/#pick=Nanbeige/Nanbeige4.3-3B-GGUF:Q8_0&all=1&ctx=32768&kv=f16&place=all&vram=8&memory=16), asking for all layers with an F16 cache gave these two plans.

| Placement | VRAM | System RAM |
| --- | ---: | ---: |
| [Cache follows the layers](https://paul-cch.github.io/which-gguf/coding-models/split/#pick=Nanbeige/Nanbeige4.3-3B-GGUF:Q8_0&all=1&ctx=32768&kv=f16&place=all&vram=8&memory=16) | 8.65 GiB | 1.09 GiB |
| [Cache in system RAM](https://paul-cch.github.io/which-gguf/coding-models/split/#pick=Nanbeige/Nanbeige4.3-3B-GGUF:Q8_0&all=1&ctx=32768&kv=f16&place=all&vram=8&memory=16&kvram=1) | 3.26 GiB | 6.59 GiB |

Keeping KV in RAM frees 5.39 GiB of VRAM in this example. It also moves attention work to the CPU, which can slow generation. [Inspect the two rows](https://paul-cch.github.io/which-gguf/data/#example=kvram) to see how compute buffers changed.

With 12 GiB of VRAM and 32 GiB of system RAM, **43 of 74 builds** fit at least one of the tested splits at 32K with an F16 cache following the layers. That leaves 1 GiB of VRAM and 3 GiB of RAM for other uses. [For 14 of those builds](https://paul-cch.github.io/which-gguf/coding-models/split/#room=1), the VRAM budget alone covers both memory pools added together at `-ngl all`.

These are llama.cpp allocation plans on software Vulkan. **Check the split on your own GPU before downloading a large model.** For example, on this driver, asking for all layers of Unsloth’s Muse Glimmer 1.5 Q8_0 gives a plan of 4.90 GiB on the device and 23.28 GiB in RAM. A card that takes more of the weights can exceed the same VRAM budget. The driver limits a storage buffer range to 128 MiB. [The Vulkan backend checks tensor sizes and supported operations](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/ggml/src/ggml-vulkan/ggml-vulkan.cpp#L20118-L20154).

[Measure generation speed](../llama_bench/) after you choose a split. The memory planner can check a GGUF before downloading the weights. To time a reply, you need to run the real weights on your hardware.

## Check your own GPU

Already saved a report? The v1.2 reader accepts v1.0 reports for the original 67 builds and v1.1 reports for the 70 builds in that release. It verifies the model label, revision and template version. Use v1.2 to test zero layers, move KV to system RAM or plan for 128K and 256K.

Use Python 3.10 or later, a sparse-file filesystem and [llama.cpp b13638](https://github.com/ggml-org/llama.cpp/releases/tag/b13638) with the backend you plan to use. Download [coding-fit.pyz](https://github.com/paul-cch/which-gguf/releases/download/coding-fit-v1.2.0/coding-fit.pyz) into the current directory. The tool uses the Python standard library. The files it checks contain shapes and synthetic metadata. There are no weights to fetch.

```sh
llama-fit-params --list-devices
python3 -I coding-fit.pyz --list
python3 -I coding-fit.pyz unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_XL \
  --device CUDA0 -c 32k --kv f16 --layers 0,1,24,all,experts
```

Replace `CUDA0` with the name of one discrete GPU. `--fit-params /path/to/llama-fit-params` selects a particular executable. For a Mac with shared memory, use the [Metal planner](https://paul-cch.github.io/which-gguf/mac/).

To get the full curve, leave `--layers` at `scan`. Save the result to a new file, then choose **Open fit.json** on the [GPU page](https://paul-cch.github.io/which-gguf/coding-models/split/#local) or in [coding-fit.html](https://github.com/paul-cch/which-gguf/releases/download/coding-fit-v1.2.0/coding-fit.html). The report stays in your browser. You can edit the budgets while looking at the measured placements.

```sh
python3 -I coding-fit.pyz unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_XL \
  --device CUDA0 -c 32k --kv f16 --layers scan --json > fit.json
```

To compare the two Nanbeige rows on your card, run both commands from the same directory. Check the **device** and **host** totals. Longer contexts are easiest to plan with the cache in RAM.

```sh
python3 -I coding-fit.pyz Nanbeige/Nanbeige4.3-3B-GGUF:Q8_0 --device CUDA0 -c 32k --kv f16 --layers all
python3 -I coding-fit.pyz Nanbeige/Nanbeige4.3-3B-GGUF:Q8_0 --device CUDA0 -c 32k --kv f16 --layers all --no-kv-offload
```

1. A number requests that many GPU layers. At `0`, the backend can still reserve GPU compute buffers. `all` requests maximum offload. `experts` adds `--cpu-moe` to `-ngl all` for models with routed experts. The numbered sweep includes prediction blocks that count toward offload.
2. `llama-fit-params` truncates each MiB figure. The reader budgets up to the next whole MiB minus one byte for each pool’s total. Components can add up to slightly less. A nonzero allocation below 1 MiB appears as zero in the CLI. The default browser table uses exact byte counts from the C++ API.
3. The automatic split maximizes weights on the GPU within both limits. Ties favor a smaller combined allocation, then lower VRAM use. If no split fits, the closest one minimizes the sum of the two shortfalls. The slider lets you compare the rest. The VRAM filter checks both pools at `all` even when a different split is selected.
4. The default grid runs from 2K through 64K in powers of two. With `--no-kv-offload`, it also covers 128K and 256K. Our software driver refused a 128K F16 cache on Nanbeige with all layers requested. You can try either placement through 256K on your own GPU and load the resulting JSON. All rows use one slot, Flash Attention, 512 batch tokens, 128 microbatch tokens, two threads and repacking off. The check includes external tables and weights the OS can page in on demand. Leave space for the driver, other processes, file cache and fluctuations during generation. The check does not measure peak usage, throughput or answer quality.

If the drive cannot make sparse files, choose another temporary directory, for example by setting `TMPDIR` on Linux. A disk utility may show the full *logical* model size for the temporary files. The tool probes sparse support first and removes the temporary directory on normal exit.

## Cache precision

The weight format in a filename does not determine the key and value formats. On CPU we tested all 74 builds twice, once per llama.cpp version, with four requests per version. For every default request the startup log reported F16 keys and F16 values. Explicit F16 reproduced the same plan. Q8_0 and Q4_0 used the requested formats.

[Open the log reader](https://paul-cch.github.io/which-gguf/coding-models/cache/#read) or download [coding-cache.html](https://github.com/paul-cch/which-gguf/releases/download/coding-fit-v1.2.0/coding-cache.html). Look for `llama_kv_cache: size` in your own startup log. If there are multiple lines, include them all. The browser reads the text locally. Shared links omit the pasted text.

For example, [Inkling 2 Mini](https://paul-cch.github.io/which-gguf/coding-models/cache/#pick=unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_XL) at 262,144 tokens needs **8.80 GB of context buffers with F16**, 4.68 GB with Q8_0 and 2.48 GB with Q4_0. The F16 log has 8,192 MiB for eight full-attention slots, 200 MiB for 40 sliding-window slots and 3.66 MiB for recurrent state. The file has 24 physical layers. [llama.cpp expands the repeated block into 48 cache slots](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/src/models/inkling2-loop.cpp#L16-L40) and [shares the weights](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/src/models/inkling2-loop.cpp#L65-L70). Counting just the physical layers misses half the attention cache.

Use the CPU-only executable for this check. It uses `-ngl 0 --fit off --repack` and inspects verbose logs at 262,144 tokens. The first command shows the four results for one file. The second saves all 296 checks for one version.

```sh
python3 -I coding-fit.pyz --check-cache --only unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_XL
python3 -I coding-fit.pyz --check-cache --fit-params /path/to/cpu/llama-fit-params current.csv
```

We used [b13638](https://github.com/ggml-org/llama.cpp/tree/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4) for all 74 builds. For the other run we used the Linux AMD64 `full-b13119` image at [d264076](https://github.com/ggml-org/llama.cpp/tree/d2640767401fd480bd939b18209b460b57a648a4) for 70 builds. Pass `--b13119` to skip the four unsupported NemoChonk files. For those, use [b13464](https://github.com/ggml-org/llama.cpp/tree/28c8a81a98cf68ddd47af5d12aa1aacdd1ca6d34) and `--only` with each NemoChonk name from `--list`. [All 592 checks](../../data/coding-cache-checks.csv) include binary hashes and the normalized cache lines.

The CPU memory index uses [5c9cd37](https://github.com/ggml-org/llama.cpp/tree/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098). Its byte counts for context agree with both CLI runs after truncation to MiB. Logged components are rounded to two decimal places. Compute allocations can differ between versions. The CLI’s host model column can omit CPU repacking buffers. Use the [CPU page](https://paul-cch.github.io/which-gguf/coding-models/) to budget total CPU memory.

### What the benchmark tells us

The [26 December OpenEvals snapshot](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard/tree/497784eade9e6d78981d7e984f1685b213d29513) supplies benchmark scores on request. The browser checks the pinned source digests and matches repository and quantization labels. Those labels do not establish which exact file revision or runtime settings produced a score. We did not rerun the benchmark.

The board’s [memory calculation](https://github.com/NielsRogge/harbor-hf-jobs/blob/20ac2ffd2d1b90e51ede54630d1c822440e68c1b/scripts/gguf_memory.py#L19-L30) starts with F16 for typical caches and adds model-specific state. DeepSeek uses a separate measurement. The [launcher accepts overrides](https://github.com/NielsRogge/harbor-hf-jobs/blob/20ac2ffd2d1b90e51ede54630d1c822440e68c1b/scripts/serve_llama.sh#L124-L126). For instance, [one GigaChat4 recipe](https://github.com/NielsRogge/harbor-hf-jobs/blob/20ac2ffd2d1b90e51ede54630d1c822440e68c1b/harbor_hf/models.yaml#L445-L457) requests Q8_0 for both. That recipe is outside our 74 builds. Look at an individual run’s startup log to confirm its precision.

## Reproduce the release

The [tables](https://huggingface.co/datasets/paulccg/which-gguf) are `coding_offload` and `coding_cache`. The 145,530 GPU plans separate weights, context and compute for the device and host. The 62,370 default plans have `no_kv_offload=false`. The 83,160 plans with KV in RAM have `no_kv_offload=true`. The totals already include `lazy_bytes`.

The [666 CLI cross-checks](../../data/coding-offload-checks.csv) cover nine requests for each build. Five use the default placement. Four move the cache to RAM, including Q4_0 with zero layers at 256K, Q8_0 with half the layers at 128K and F16 with all layers requested at 256K. Each multi-part model includes all numbered files and any separate `--ple` table.

Run from the root of a fresh checkout. The tests and bundle builders need Python 3.10+ and Node.js 22+. They run without a GPU, network or model files.

```sh
python3 -IB tests/test_coding_gpu.py
node --test tests/coding*.test.js
python3 -IB tools/coding_gpu/cache_data.py
python3 -IB tools/coding_gpu/bundle.py coding-fit.pyz
python3 -IB tools/coding_gpu/offline.py coding-fit.html
python3 -IB tools/coding_gpu/offline.py --cache coding-cache.html
```

For the software Vulkan grid, we used Linux x86-64, Python 3.12, Requests 2.34.2, PyArrow 27.0.0, a C++17 compiler and Mesa lavapipe `23.2.1-1ubuntu3.1~22.04.4`. Adjust the software ICD path for your distribution. The commands use the [343,480-byte archive](../../data/coding-templates.tar.xz). Allow several hours for the full grid. Add `--only ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF:IQ2_S` to `measure.py` for a 1,848-plan example. The exporter expects the complete grid.

```sh
work=$(mktemp -d)
git clone --branch b13638 --depth 1 https://github.com/ggml-org/llama.cpp.git "$work/llama"
curl -fL https://github.com/ggml-org/llama.cpp/releases/download/b13638/llama-b13638-bin-ubuntu-vulkan-x64.tar.gz \
  -o "$work/release.tar.gz"
echo "e5cccb60b9e434a8a45cd838684c584ea2aa761d6d855e194241283645d9095d  $work/release.tar.gz" | sha256sum -c -
mkdir "$work/bin"
tar -xzf "$work/release.tar.gz" --strip-components=1 -C "$work/bin"
export LD_LIBRARY_PATH="$work/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json
export GGML_VK_VISIBLE_DEVICES=0 GGML_VK_DISABLE_COOPMAT=1 GGML_VK_DISABLE_COOPMAT2=1 LP_NUM_THREADS=1
c++ -std=c++17 -O2 -Wall -Wextra tools/coding_gpu/split.cpp \
  -I"$work/llama/include" -I"$work/llama/src" -I"$work/llama/ggml/include" \
  -L"$work/bin" -Wl,-rpath,"$work/bin" -lllama -lggml -lggml-base -o "$work/split"
python3 -IB tools/coding_gpu/measure.py --templates data/coding-templates.tar.xz \
  --planner "$work/split" --lib "$work/bin" --out "$work/runs"
python3 -IB tools/coding_gpu/results.py "$work/runs" "$work/export"
python3 -IB tools/coding_gpu/cache_data.py --parquet "$work/coding_cache.parquet"
cmp data/coding-offload-checks.csv "$work/export/coding-offload-checks.csv"
cmp data/coding_offload.parquet "$work/export/coding_offload.parquet"
cmp data/coding_cache.parquet "$work/coding_cache.parquet"
```

Compare decoded rows if your library versions produce different compression. The [CPU rebuild instructions](../../GUIDE.md#coding-models-and-openevals) use the pinned file list to read public headers. With those headers and the CPU plans still in `WORKDIR`, run `python3 tools/coding_gpu/sizing.py --out "$work/templates"`. All [1,776 CPU plans](../../data/coding-template-checks.csv) agreed before and after removing nonstructural metadata. The archive has 114 unique templates for 117 distinct source files.

The [data license](../../data/LICENSE.md) covers our original numerical tables and structural indexes. Each source model retains its own terms. Code is [MIT licensed](../../LICENSE).
