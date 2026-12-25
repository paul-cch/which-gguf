# Does the 13.74 GiB Qwen4 pair also save 8 GiB of VRAM?

On the two graphics backends we checked, changing just the lookup table cut **8.05 GiB from the download** and left the graphics device’s weight allocation unchanged. The savings appeared on the host. On Apple silicon both draw from the same memory pool.

We paired [Unsloth’s UD-IQ2_XXS first file](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ2_XXS) with four different second files. Each second file contains one tensor, `per_layer_token_embd.weight`. Qwen4 uses recent tokens to look up rows in that tensor. Each of its 160,003,584 rows has 128 values.

| Second file | Bytes per row | Pair on disk | CPU plan | Apple M3 plan | Software Vulkan device + host |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Unsloth IQ4_NL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ2_XXS) | 72 | 21.79 GiB | 22,247 MiB | 22,257 MiB | 10,553 + 11,715 MiB |
| [Qmint Q2_0-opt](https://huggingface.co/qmint-ai/Qwen4-35B-A3B-GGUF/tree/31042fdb397e7edf2b49b8b0c43090049da62250/ple-shards) | 36 | 16.43 GiB | 16,753 MiB | 16,764 MiB | 10,553 + 6,222 MiB |
| [Our PTQ1_0](https://huggingface.co/paulccg/Qwen4-35B-A3B-Engram-GGUF/tree/a20944f55e6a5371e9e8ba8584f52cdace9a4ae0/UD-IQ2_XXS) | 28 | 15.23 GiB | 15,533 MiB | 15,543 MiB | 10,553 + 5,001 MiB |
| [Qmint Q1_0](https://huggingface.co/qmint-ai/Qwen4-35B-A3B-GGUF/tree/31042fdb397e7edf2b49b8b0c43090049da62250/ple-shards) | 18 | 13.74 GiB | 14,007 MiB | 14,017 MiB | 10,553 + 3,475 MiB |

These are `llama-fit-params` estimates at 16,384 tokens, one slot, Q8_0 keys and values, flash attention, 512/128 batches and no repacking. Each total adds the reported weights, context and compute allocations in whole MiB. Apple M3 uses the sum of the Metal and host rows. We used llama.cpp b13638 on a Linux CPU and Mesa’s software Vulkan driver and b13368 on Apple M3. We requested all layers on each graphics device with automatic fitting disabled. We haven’t measured a physical discrete GPU or CUDA.

[All 300 estimates and eight unsupported cases](../../data/qwen4-ple/plans.csv) · [Exact revisions, paths and SHA-256 digests](ple-files.json)

## Why the smallest file can behave differently

llama.cpp [b13638 uses a 4 GiB threshold](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/src/llama-model-loader.cpp#L1192-L1217) for automatic on-demand reads of this tensor. Q1_0 falls below it. The three larger tables clear it. We verified the selected byte count with `llama_model_lazy_size`. Try `--lazy-mode on` if you want to test on-demand reads with Q1_0 too. This requires memory mapping.

The planner counts file-backed model buffers even when only some pages are in RAM. At 16K, switching between `auto`, `on` and `off` left the weight estimates unchanged. Measure peak resident memory on your prompts and leave room for the OS, tokenizer and other apps.

At 262,144 tokens the software Vulkan driver refused `SET_ROWS` for the key cache on all four pairs with F16 or Q8_0. Q4_0 returned a plan. With `--no-kv-offload`, all three returned plans. The cache then uses system RAM. These checks cover allocation. Answer quality at 262K remains untested.

## Check the memory plan

[Compare the four tables online](https://paul-cch.github.io/which-gguf/qwen4-ple/) · [Save the standalone HTML calculator](https://github.com/paul-cch/which-gguf/releases/download/qwen4-ple-fit-v1.0.0/qwen4-ple.html) · [Download ple-fit.pyz](https://github.com/paul-cch/which-gguf/releases/download/qwen4-ple-fit-v1.0.0/ple-fit.pyz)

The page shows the plans above for a range of contexts. To compare with your own backend, download `ple-fit.pyz` (13,792 bytes, SHA-256 `bdc05b64d9da4e71975cf34c1a5cef0f876299cd72fc0bb77ad73e5b232fd91f`). Run these commands in the same folder.

Use Python 3.10+ and a recent llama.cpp build with `llama-fit-params`. The planner uses sizing metadata and sparse files, so it can run offline without any weights. See [the build steps](#rebuild-the-offline-planner).

```sh
python3 ple-fit.pyz
llama-fit-params --list-devices
python3 ple-fit.pyz --device MTL0 --context 32768 --kv f16
python3 ple-fit.pyz --device Vulkan0 --context 262144 --kv q8_0 --no-kv-offload --json
```

Choose the device name your build reports. The planner also accepts `--cpu-moe`, `--layers 24`, `--lazy on` and `--fit /path/to/llama-fit-params`. Run it on a filesystem that supports sparse files.

With the real files, compare one estimate directly. Change `$FIRST` and `$TABLE` to the paths on your machine. The second file can keep its original name and live outside the first file’s directory.

```sh
llama-fit-params -m "$FIRST" --ple "$TABLE" --offline --fit-print on --fit off \
  -ngl 0 -b 512 -ub 128 -t 4 -tb 4 --no-repack -fa on -c 16384 -ctk q8_0 -ctv q8_0
```

The CLI prints weights, context and compute separately. With Q1_0 our CPU returned `Host 13598 280 129`.

## Answer comparison plan

**[Results and commands](answers.md)** · [Inspect all 1,267 answers and peak memory](https://paul-cch.github.io/which-gguf/qwen4-ple/answers/) · [Original plan](https://github.com/paul-cch/which-gguf/blob/df4f60dadfe08dd762f93ae0d0857dab11c00f48/tools/engram/ple.md#how-we-will-compare-answers)

Q1_0 changed 137 answers compared with IQ4_NL. Switching Q1_0 from automatic loading to on-demand reads lowered peak RAM in all six groups and left all scores unchanged. We kept the original rules below for reference.

We set these rules after seeing our [earlier PTQ1_0 cache results](../cache_study/batching.md), the [WikiText comparison](README.md#smaller-first-file-separate-comparison) and Qmint’s published numbers. We chose the question because a smaller download is useful only if the resulting model still suits the task. This test is exploratory.

1. Keep the 11,876,524,128-byte UD-IQ2_XXS first file identical. Its SHA-256 starts with `a3279790ac5e` in both Unsloth’s and our repository. Pass one of the four second files explicitly to the same llama.cpp b13638 split loader used by `--ple`. Validate full-file hashes before inference. Qmint’s optimized Q2_0 is a different file from our previous Q2_0.
2. Use the same [1,267 WinoGrande validation items and scoring rule](../cache_study/wino.md) with no chat template. For each of two prefixes score the same sentence ending. Choose the smaller sum of negative log probabilities, award exact ties to option one and count ties. The scorer sees no labels.
3. Use the Linux Haswell backend, four CPU threads, no repacking, memory mapping, automatic lazy mode, F16 cache and flash attention. Keep the six interleaved partitions and batches from the earlier experiment, up to eight sequences, 128 input tokens per batch, 256 positions per sequence. Each table scores 14,200 target tokens after decoding 53,111 input tokens. Run a separate serial check on the first 24 questions for each table.
4. For Q1_0 repeat the 212 questions in partition zero and the 24-question serial control with `--lazy-mode on`. Compare scores and choices within each of those two groups. For PTQ1_0 compare the new score file hashes with the seven saved F16 files from the earlier numbered pair.
5. Report correct answers and the counts and zero-based IDs of choices gained and lost for all six pairs. Treat IQ4_NL as the reference when describing savings. The reference already has quantized weights. Keep the serial checks and forced loading modes out of the main totals.
6. Measure fresh process peak RSS with Linux `wait4` for each partition. Read `/proc/self/smaps` after model load and after scoring. Match the second file’s device and inode. Resident file pages may be shared or reclaimed. Each prompt touches only part of the table. These observations cannot establish a minimum RAM requirement or predict a GPU allocation.

A single English forced-choice task can miss changes in chat, recall, reasoning or code. Small differences in totals can conceal many different choices. We won’t rank general model quality from these numbers.

## Run the comparison locally

Use Linux with Python 3.11+ and the [pinned runtime and sources](../cache_study/matched.md#run-on-your-own-text). Keep the original numbered name of the first file. Supply one second file at a time. The directory containing earlier scores can be reused with a different table, and the same first file works for every table.

```sh
bash tools/engram/build-ple.sh "$LLAMA_SRC" "$LLAMA_BIN" ./ple-score
hf download ikawrakow/winogrande-eval-for-llama.cpp winogrande-debiased-eval.csv \
  --repo-type dataset --revision 93f7fb0697ca6cd2c7e5727dcba3b7200fa4014c --local-dir ./inputs
CSV=./inputs/winogrande-debiased-eval.csv

python3 tools/engram/ple_quality.py --csv "$CSV" --out ./private-ple \
  --binary ./ple-score --runtime "$LLAMA_BIN" --first "$FIRST" --table Q1_0 --ple "$TABLE"
python3 tools/engram/ple_quality.py --csv "$CSV" --out ./private-ple --table Q1_0 --check
```

Repeat with `IQ4_NL`, `PTQ1_0` and `Q2_0-opt` and the matching file for each. After all four runs, compare them without loading any weights.

```sh
python3 tools/engram/ple_quality.py --csv "$CSV" --out ./private-ple --combine
```

The [patch](ple-score.patch) adds the two-file loader and memory observations to a private copy of [our scorer](../cache_study/wino_score.cpp). It leaves llama.cpp untouched. The first 16 test questions on SmolLM2-135M-Instruct Q4_K_M gave identical score files with a single GGUF, the numbered pair and both loader settings. That check exercises the scoring path. SmolLM2 has no Qwen4 lookup table.

Keep the input text, scores and logs private. WinoGrande is by Sakaguchi, Le Bras, Bhagavatula and Choi. See [the original paper](https://arxiv.org/abs/1907.10641).

## Rebuild the offline planner

Use the original Unsloth pair or the first 11,006,560 and 192 bytes from those two files. The [template generator](../shape.cpp) removes the vocabulary strings, merges and chat template. The other three 192-byte headers differ from the original in their tensor type. The packer rebuilds them and checks each against the original publisher’s header hash. Every working estimate in the CSV matched a second run using the real headers.

```sh
c++ -O2 -std=c++17 tools/shape.cpp -I"$LLAMA_SRC/ggml/include" \
  -L"$LLAMA_BIN" -lggml-base -o shape
LD_LIBRARY_PATH="$LLAMA_BIN" python3 tools/engram/ple_bundle.py \
  --first "$FIRST" --original "$ORIGINAL_IQ4_NL" --shape ./shape --out ple-fit.pyz
```

The archive contains sizing information and code. It cannot generate text.

To rebuild the standalone page from a checkout, use `python3 tools/engram/ple_page.py --offline qwen4-ple.html`. The builder checks all 308 CSV rows and the file manifest. Use `node --test tests/qwen4-ple.test.js` to check every allocation, link and pair of commands.
