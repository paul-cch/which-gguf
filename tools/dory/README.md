# What do extra loops cost in Nemotron Dory 2.0?

At 128K context, four loops and F16 cache, [maternion’s Q4_K_M](https://huggingface.co/maternion/Nemotron-Labs-Dory2.0-4B-GGUF/tree/0a514db9d094235f673cca9886a91377b44d1288) needs **10.40 GiB** of planned CPU buffers with a cache for each loop. Keeping only the last loop brings that to **5.90 GiB**. Both settings use the same 2.76 GB download. Reusing the cache can change the answers.

[Compare your settings](https://huggingface.co/spaces/paulccg/nemotron-dory2-gguf) · [Get the Linux CPU kit and offline calculator](https://github.com/paul-cch/which-gguf/releases/tag/dory-v1.1) · [All plans](../../data/dory-plans.csv) · [Six CPU checks](../../data/dory-cpu.json)

## Start small

For a first run, [try two loops at 4K](https://paul-cch.github.io/which-gguf/nemotron-dory-2/?file=maternion%2FQ4_K_M&ctx=4096&loops=2&mode=per_loop&kv=f16&ram=8&reserve=2). The calculator gives the source, full checksum and server command. The Linux kit contains a terminal client, local API server and memory checker. See the [launcher instructions](linux.md). Dory needs support for the `dory2` architecture. We used the [llama.cpp revision named by NVIDIA](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/blob/d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be/README.md#quick-start-guide).

To try four loops with the smaller cache in an existing command, replace the loop overrides with this argument.

```sh
--override-kv 'dory2.num_loops=int:4,dory2.recurrent_kv_cache_mode=str:last_loop'
```

To switch back, replace `last_loop` with `per_loop`. The 57 listings use 49 different files. Of the 56 that default to separate caches, 47 default to four loops and nine to three. The [2.49 GB Last Loop Q4_K mix](last_loop/) defaults to four loops and last-loop caching. The **File default** column and the reset button for the selected file use both settings. Downloading an identically named file from another publisher can change other settings or even the quantization recipe. Compare SHA-256 before reusing a file. The browser's size and header check narrows the search locally. Verify the entire file before you run it.

## What we measured

The plans describe one Linux CPU server slot, no speculation, no weight repacking, Flash Attention, 2 threads, batch and microbatch 512 and equal K and V formats. All capacities are in tokens, with 1K equal to 1,024. The totals include model weights, context and compute. Memory mapping and runtime overhead can make observed process memory differ in either direction.

| Context | Four separate loop caches | Last loop only | Difference |
|---:|---:|---:|---:|
| 4K | 3.01 GiB | 2.87 GiB | 144 MiB |
| 32K | 4.68 GiB | 3.56 GiB | 1.125 GiB |
| 64K | 6.59 GiB | 4.34 GiB | 2.25 GiB |
| 128K | 10.40 GiB | 5.90 GiB | 4.5 GiB |
| 256K | 18.02 GiB | 9.02 GiB | 9 GiB |

These totals use the same maternion Q4_K_M file with F16 keys and values. The difference comes from attention. Dory runs the middle 24 of its 52 layers up to four times. Three attention layers fall inside the repeated section and three outside. With separate caches, four loops require 3 + 4 × 3 = 15 key and value sets. Last-loop caching needs six. At 256K, each set stores 262,144 tokens × 8 heads × (128 key + 128 value) × 2 bytes = 1 GiB. Each pass still needs its own recurrent state. Across the 11 recurrent layers in that section, moving from one pass to four adds about 29 MiB.

For quantized keys and values, the planner includes the block scales and the fork’s rotation buffers. [replay.py](replay.py) derives context bytes directly from layer counts and dimensions. [plan.cpp](plan.cpp) asks llama.cpp for its own allocation breakdown and reports an error if it cannot create the expected context. The export checks those results against the independent calculation.

### Why does llama-fit-params print a larger estimate?

The single chat slot reserves space for one output. The sizing utility plans for batch-sized output, here 512. Its `Host` row lists model, context and compute in whole MiB, each rounded down. Use `fit_compute_bytes` and `fit_total_bytes` for that comparison. For a live server, compare `model_bytes`, `context_bytes` and `compute_bytes` against the host device in the initial `/models/sse` event. The calculator gives both checks.

### Full-file checks

We ran the complete maternion Q4_K_M on a Linux x86-64 CPU at 4,096 tokens of capacity. Each run answered the same arithmetic question. The [JSON evidence](../../data/dory-cpu.json) contains the exact prompt, flags, binary hashes and results. The two-loop per-loop run used separate processes to answer the question and collect allocations because the initial log omitted memory details. We increased logging for the allocation run and kept the same model, binary and inference settings.

| Loops | Attention cache | K and V | Server context bytes | Answer |
|---:|---|---|---:|---:|
| 2 | Per loop | F16 | 182,329,344 | 42 |
| 2 | Last loop | F16 | 131,997,696 | 42 |
| 4 | Per loop | F16 | 303,267,840 | 42 |
| 4 | Last loop | F16 | 152,272,896 | 42 |
| 4 | Last loop | Q8_0 | 105,578,496 | 42 |
| 4 | Last loop | Q4_0 | 80,412,672 | 42 |

All six reported the planned bytes in all three categories. One short prompt checks that generation works. It tells us little about response quality. We did not fill a 256K window, benchmark speed, test CUDA or run inference on all 49 weight files.

We also unpacked the [Linux kit](https://github.com/paul-cch/which-gguf/releases/tag/dory-v1.1) in an empty directory. Its memory checker matched all 192 batch estimates for the complete maternion Q4_K_M. The bundled CLI returned 42 for six times seven. The bundled server returned 42 for 17 + 25 and reported 2,755,214,592 bytes for the model, 182,329,344 for the context and 170,020,928 for compute. These checks used two loops, a separate cache per loop, F16 and 4K.

We also ran the [Last Loop conversion](last_loop/) at 4K. The [F16 and Q8_0 runs](../../data/dory-last-loop/chat.json) used the file’s defaults and matched the planned server buffers. For this file the calculator’s 192 rows correspond to the [full-file plans](../../data/dory-last-loop/plans.csv). The public grid adds the model repository and revision. The `default_mode` column names the cache setting stored in each file. The `mode` column names the setting used in that row.

## Reproduce the grid

Use Linux x86-64, Python 3.11 or later with Requests, Git, CMake, a C++17 compiler, util-linux and Node.js 20 or later. Run the following from the root of this repository. Use a fresh working directory on a filesystem that supports sparse files.

```bash
set -eu
work="$(mktemp -d)"
export DORY_SRC="$work/llama.cpp" DORY_BIN="$work/build/bin"
git clone --filter=blob:none --no-checkout https://github.com/shan18/llama.cpp.git "$DORY_SRC"
git -C "$DORY_SRC" checkout --detach c7a2009584dce855eb7dece379010e89f1ceb521
cmake -S "$DORY_SRC" -B "$work/build" -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=ON -DGGML_CUDA=OFF -DGGML_METAL=OFF \
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_LLGUIDANCE=OFF -DLLAMA_CONNECT=OFF
cmake --build "$work/build" --target llama-fit-params llama-server -j 2
bash tools/dory/build.sh "$work/plan"
export LD_LIBRARY_PATH="$DORY_BIN" OMP_NUM_THREADS=1
unset LLAMA_ATTN_ROT_DISABLE GGML_BACKEND_PATH
python3 tools/dory/replay.py "$work/plan" "$work/headers" "$work/chat.csv" --fetch
python3 tools/dory/replay.py "$work/plan" "$work/headers" "$work/batch.csv" \
  --batch-outputs --fit "$DORY_BIN/llama-fit-params"
python3 tools/dory/export.py "$work/chat.csv" "$work/batch.csv"
node tools/dory/check.cjs
python3 tools/deepseek/offline.py "$work/dory.html" --page nemotron-dory-2
```

The first sweep fetches approximately 390 MB of headers. It verifies the byte ranges and hashes in [manifest.json](manifest.json). Temporary sparse files preserve tensor offsets, with no weight data. Use them only for planning. The second sweep uses the same headers. Omit `--fit` for a faster replay without the separate CLI comparison. The full comparison launches 9,408 explicit cases and 49 additional checks at each file’s defaults.

There are eight contexts from 2K through 256K, four loop counts, two attention modes and three cache formats. That makes 192 settings per file. After mapping identical files back to every publisher, each sweep contains 10,944 rows. The last three commands verify the combined table and browser data, test the commands and share links, then produce a single HTML file that works offline.

## Package the Linux programs

The [build script](linux.sh) compiles the original fork with a fixed CPU target and dynamic system libraries. To reproduce the package, use the same clean source checkout and an empty output path. Install Ninja, OpenMP and GNU binutils.

```bash
bash tools/dory/linux.sh "$DORY_SRC" "$work/linux"
python3 tools/dory/package.py "$DORY_SRC" "$work/linux" "$work/dory-cpu-x86_64.tar.gz"
```

The archive includes upstream MIT and third-party notices. The [ggllm.cpp license](licenses/ggllm-MIT.txt) comes from [cmp-nct/ggllm.cpp](https://github.com/cmp-nct/ggllm.cpp/blob/master/LICENSE). Binary checksums can vary with the compiler and library versions. The calculator and kit contain no model weights. Follow each publisher’s terms and [NVIDIA’s OpenMDW-1.1 license](https://openmdw.ai/license/1-1/) for the models.
