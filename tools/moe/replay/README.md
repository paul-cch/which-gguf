# What does a larger expert cache save?

On Granite 1B, raising the cache from 256 to 384 MiB cut small-batch uploads from **7.07 to 2.99 GiB**. Both runs chose the same experts. We replayed the 384 MiB recording at 256 MiB and checked the prediction against a separate run of llama.cpp. All 9,703 hits, 8,545 misses and 7,239.78 MiB of uploads matched.

[Replay the recording](https://paul-cch.github.io/which-gguf/moe/replay/) · [Open the log reader](https://paul-cch.github.io/which-gguf/moe/replay/#logs) · [Download the offline files and recordings](https://github.com/paul-cch/which-gguf/releases/tag/moe-replay-v1.0.0)

## Try it without a model

Open [moe-replay.html](https://github.com/paul-cch/which-gguf/releases/download/moe-replay-v1.0.0/moe-replay.html) in a browser with WebAssembly. Or download [moe-replay.cjs](https://github.com/paul-cch/which-gguf/releases/download/moe-replay-v1.0.0/moe-replay.cjs) and run it with Node.js 20 or later. Each file includes the same replay engine and six examples. Both work offline.

```sh
node moe-replay.cjs --example granite --mib 256,320,384
node moe-replay.cjs --example inkling-map --mib 2048,4096 --format json
node moe-replay.cjs --example qwen4-tides --share 0.5 --preload 1 > totals.csv
```

Check `skipped` first. A small cache can bypass an entire lookup. The replay shows its size in `skipped_ids` and leaves its cost unknown. A row with fewer uploads because it skipped work can look much better than it is. Use the `total` row **or** the two buckets. Adding all three counts everything twice.

For a real decision, [check the memory plan first](https://paul-cch.github.io/which-gguf/moe/), then run two promising settings on your own hardware. A hit rate cannot tell you tokens per second. The CPU, interconnect, device, memory pinning and overlap all affect timing. See [llama.cpp’s tuning guide](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/docs/moe-cache.md).

## Use your own workload

If you have the final `llama_moe_cache: ubatch` log lines, paste them into the log reader. It checks each line separately. It cannot infer other cache sizes from totals alone.

To try other sizes, record a short trace on Linux with [llama.cpp b13638](https://github.com/ggml-org/llama.cpp/releases/tag/b13638). Use a trusted MoE model and enough cache for your batches. Pick a fresh filename. Stop llama.cpp cleanly so the file is complete.

```sh
umask 077
dir=$(mktemp -d) &&
LLAMA_MOE_CACHE_TRACE="$dir/routes.mct" LLAMA_MOE_CACHE_WARMUP=0 \
llama-completion -m ./model.gguf -ngl all --cpu-moe --no-repack \
  --moe-cache-mib 4096 --moe-cache-cpu-share 0 --no-warmup \
  -c 512 -b 32 -ub 32 -lv 4 --no-conversation --temp 0 \
  -p "A path along the river" -n 96 &&
node moe-replay.cjs --file "$dir/routes.mct" --mib 2048,3072,4096
```

The trace contains expert selections that can reveal information about your input. Keep it private. The page reads files in a local worker and clears the file when you choose a bundled example. The CLI writes aggregates to standard output. Neither needs to send your trace anywhere. For the specific Inkling file below, add `--inkling` when opening a local recording.

The reader accepts little-endian MCT1 traces with up to 16 MiB, 500,000 lookups and 524,288 physical expert slots. Record small batches of up to 32 tokens. The file captures only lookups that reached the host cache. Large batches, other CPU work, ordinary layer transfers and startup copies can fall outside those counters. Recording disables in-graph lookups, which can change performance.

## What we measured

[IBM Granite 3.0 1B A400M Instruct, Q4_0 by bartowski](https://huggingface.co/bartowski/granite-3.0-1b-a400m-instruct-GGUF/tree/0e1c3cecaa6e49ac0721be91ef441ec72eae62d4) ran on Mesa software Vulkan on Linux. We measured the upload counters that llama.cpp printed. This setup cannot measure physical PCIe traffic. The first two runs used the same 30-token prompt and 96 greedy predictions. The recorded lookups and output hashes matched across those runs. A third run used preloading, a 50% CPU share and 32 predictions. Its selections differed, so replay that recording separately.

| Cache | Batch | Hits | Misses | Misses on CPU | Uploaded MiB |
|---|---:|---:|---:|---:|---:|
| 384 MiB | ≤8 | 14,634 | 3,614 | 0 | 3,060.56 |
| 256 MiB holdout | ≤8 | 9,703 | 8,545 | 0 | 7,239.78 |
| Both cold runs, each | >8 | 0 | 698 | 0 | 591.56 |
| 384 MiB, preload and CPU | ≤8 | 4,527 | 1,433 | 711 | 611.84 |
| 384 MiB, preload and CPU | >8 | 417 | 282 | 138 | 122.16 |

The two cold recordings each contain 2,304 layer lookups. Of those, 23 cover 30 prompt tokens and 2,281 cover one token. The last prompt layer looks up one position. Counting the whole small bucket as generation would include some prompt work. Within a lookup, a repeated selection counts once. The hit rate divides hits by hits plus misses.

### How much does the route depend on the input?

We fed the first 256 tokens of [a story](map.txt) and [a Python program](tides.txt) one token at a time through two larger GGUFs on Linux CPU. We captured the selected experts and then **simulated** a 4,096 MiB cache on one device, initially empty with no misses assigned to the CPU. These are fixed inputs. No text was generated in these four runs.

| Recording | Slots | Hit rate | Estimated uploads |
|---|---:|---:|---:|
| [Inkling 2 Mini · story](https://paul-cch.github.io/which-gguf/moe/replay/#trace=inkling-map) | 935 / 3,072 | 89.56% | 43.11 GiB |
| [Inkling 2 Mini · Python](https://paul-cch.github.io/which-gguf/moe/replay/#trace=inkling-tides) | 935 / 3,072 | 85.54% | 60.15 GiB |
| [Qwen4 · story](https://paul-cch.github.io/which-gguf/moe/replay/#trace=qwen4-map) | 4,718 / 10,240 | 94.13% | 4.03 GiB |
| [Qwen4 · Python](https://paul-cch.github.io/which-gguf/moe/replay/#trace=qwen4-tides) | 4,718 / 10,240 | 91.70% | 5.81 GiB |

Each model has its own tokenizer and expert sizes. Two short excerpts cannot establish how prose and code compare in general. Even the same input can route differently when you change the backend or batch size.

We checked that last point with Granite. A fourth software Vulkan run used `-ub 1 -n 2`. We also fed the same 30 prompt tokens through the CPU capture tool with one thread. Across the 691 layer positions present in all three prompt traces, the one-token Vulkan route shared 648 complete eight-expert sets with CPU and 663 with batched Vulkan. Counting individual memberships, 5,485 and 5,500 of 5,528 matched respectively. We ignored order within a set and excluded the final layer at the first 29 positions because the batched run omitted it.

## Reproduce the comparison

Run these commands from the repository root with Python 3.10+ and Node.js 20+. Use a trusted llama.cpp checkout at `cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4`.

```sh
src=/path/to/llama.cpp
tool=tools/moe/replay
python3 -I "$tool/page.py" --extract traces --offline moe-replay.html --cli moe-replay.cjs
python3 -I "$tool/compare.py" "$src" --cli ./moe-replay.cjs --csv check.csv
cmp check.csv "$tool/comparison.csv"
node --test tests/moe-replay*.test.js
python3 -I tests/test_moe_replay.py
```

[All 116 comparisons](comparison.csv) check the allocated slots in each group and the total uploaded bytes. The [pinned Python tuner](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/scripts/moe-cache-tune.py) read the Granite and Qwen4 inputs unchanged for 100 checks. For the other 16, [compare.py](compare.py) restores Inkling’s missing scale strides and maps logical visits to physical layers before calling the same upstream code. These 16 use zero CPU share. The two implementations share the same assumptions about that map.

To repeat the prompt alignment and separate holdout checks, put `granite-holdout.mct`, `granite-step.mct` and `granite-cpu.records` from the [release](https://github.com/paul-cch/which-gguf/releases/tag/moe-replay-v1.0.0) beside the extracted `traces/granite.mct`. Add `--recordings traces` to the comparison command. Verify the files with `SHA256SUMS` first.

### Capture Granite

[The manifest](measurements.json) gives the prompt, file names, hashes, log lines and settings. With the verified model at `./granite.gguf` and the software Vulkan device selected, start with the following.

```sh
umask 077
prompt=$(python3 -c 'import json; print(json.load(open("tools/moe/replay/measurements.json"))["model"]["prompt"])')
dir=$(mktemp -d) &&
LLAMA_MOE_CACHE_TRACE="$dir/granite.mct" LLAMA_MOE_CACHE_WARMUP=0 LLAMA_MOE_CACHE_IN_GRAPH=0 \
llama-completion --offline -m ./granite.gguf -ngl all -dev Vulkan0 \
  --cpu-moe --no-repack --moe-cache-mib 384 --moe-cache-cpu-share 0 \
  -c 512 -b 32 -ub 32 -t 1 -fa on -lv 4 --fit off --no-warmup \
  --no-conversation --no-display-prompt --ignore-eos --temp 0 \
  --seed 7 --log-colors off -p "$prompt" -n 96
```

For the holdout, change the filename and use 256 MiB. For the warm recording, change the filename, set `LLAMA_MOE_CACHE_WARMUP=1` and use `--moe-cache-cpu-share 0.5 -n 32` at 384 MiB. Expert preloading and the general inference warmup are separate controls. For the one-token check, start from the cold 384 MiB command and change the filename, `-ub` and `-n`. The header includes device memory information. Compare the lookup section separately when free memory differs.

### Capture Inkling and Qwen4

The CPU runs used [Unsloth Inkling 2 Mini UD-IQ4_XS](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/blob/8078d149286eec7193795413b9e0643da6d11fa1/Inkling-2-Mini-UD-IQ4_XS.gguf) and [Qwen4 35B A3B UD-IQ2_XXS with PTQ1_0](https://huggingface.co/paulccg/Qwen4-35B-A3B-Engram-GGUF/tree/v1.1/UD-IQ2_XXS). Each first eight-token route also matched a separate short run on that model. The capture uses four AVX2 threads, F16 keys and values, Flash Attention, 2,048 context, no repacking and model-specific special tokens. It reads `ffn_moe_topk` through the public evaluation callback.

Set `lib` to the matching b13638 Linux CPU release directory. Choose the CPU backend for your machine. Set `model` to the single Inkling file or the first of the two Qwen4 shards.

```sh
lib=/path/to/linux-cpu-libs
model=/path/to/Inkling-2-Mini-UD-IQ4_XS.gguf
kind=inkling
bash "$tool/build-capture.sh" "$src" "$lib" ./capture
LD_LIBRARY_PATH="$lib" GGML_BACKEND_PATH="$lib/libggml-cpu-haswell.so" \
  ./capture "$model" "$tool/map.txt" 256 4 story.records
```

For the cache geometry, use the matching b13638 Vulkan build and one device. The sizing run reads metadata. We checked that the Qwen4 IQ4_NL and PTQ1_0 pairs have the same expert geometry. The helper validates group order, strides and alignment, then normalizes the one-device split to 1.

```sh
dir=$(mktemp -d) &&
LLAMA_MOE_CACHE_TRACE="$dir/header.mct" LLAMA_MOE_CACHE_WARMUP=0 \
llama-fit-params --offline --fit-print on -m "$model" -ngl all -dev Vulkan0 \
  --no-repack --cpu-moe --moe-cache-mib 4096 -c 32768 -fa on \
  -ctk f16 -ctv f16 -b 512 -ub 128 -t 2 -lv 4 &&
python3 -I "$tool/make_trace.py" "$kind" "$dir/header.mct" story.records story.mct
```

Switch `kind` to `qwen4` for the Qwen4 pair. Change the text and output paths for `tides.txt`. The helper expects exactly 256 tokens by default and refuses a different layout. It cannot turn a CPU run into a hardware speed measurement.

### Replay rules and limits

[build.sh](build.sh) extracts the unmodified `moe_cache_lru` structure from [llama-moe-cache.cpp](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/src/llama-moe-cache.cpp). With Emscripten 7.0.5, run `bash tools/moe/replay/build.sh "$src" ./replay.wasm` and compare the result with [engine.wasm](../../../docs/moe/replay/engine.wasm). [engine.cpp](engine.cpp) supplies the cache initialization and per-layer CPU miss carry. [core.js](../../../docs/moe/replay/core.js) budgets the aligned banks, checks the input and counts traffic. [License notices](../../../docs/kv-lab/engine-licenses.txt) accompany both standalone files.

* Each group reserves a look-ahead slot. A positive CPU share also reserves up to 64 zero slots. The share applies once a group is full. A large lookup can still need device copies with a 100% CPU share.
* The small bucket follows the runtime’s threshold of eight times the header’s expert count per token. The default CPU cutoff is 31 tokens here. Device availability and graph placement can change eligibility.
* Only the named Inkling file gets a special map. Logical visits 24 through 47 reuse `6 + (layer - 24) % 12`, including its slots and clock. Each visit keeps its own fractional CPU carry. The first 20 physical layers have two extra four-byte scale values per expert. The MCT1 header counts those bytes on the host but omits their individual strides. Other unexpected scale layouts are rejected.
* Uploaded bytes cover expert copies on recorded misses. Preload, bypasses, borrowed compute buffers and work outside the recorded cache can change total memory traffic. A new CPU share or cache size can also change the model’s actual route.
