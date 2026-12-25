# Do mixed KV caches behave differently with more preceding text?

[Open the comparison](https://paul-cch.github.io/which-gguf/kv-precision/#model=qwen4&cache=q8k&ctx=16384) · [Download the offline viewer](https://github.com/paul-cch/which-gguf/releases/download/kv-precision-v1.0.0/kv-precision.html) · [Original protocol](https://github.com/paul-cch/which-gguf/blob/2f9ba679f18572cfc98d83a6b804e562212942e6/tools/cache_study/matched.md)

**Which side should get eight bits?** With the same four endings, neither arrangement won at every length. On Qwen4, Q8 keys and Q4 values gave 0.53% higher perplexity than the reverse at 2K and 0.075% lower at 16K. On Glimmer the two arrangements were within 0.2% at both lengths.

The first two columns below divide perplexity with Q8 keys and Q4 values by perplexity with Q4 keys and Q8 values. Below 1 favors Q8 keys. The last column divides the 16K ratio by the 2K ratio. A fall in that ratio means the comparison shifted toward Q8 keys as we added preceding text.

| Text model | 2K | 16K | 16K ratio / 2K ratio |
| --- | ---: | ---: | ---: |
| Qwen4 35B A3B | 1.005317 | 0.999246 | 0.993961 |
| Muse Glimmer 1.5 30B | 1.000034 | 0.998087 | 0.998053 |

The comparison shifted toward Q8 keys in three of four passages on each model. These small shifts depend on the passage. Even similar perplexities can hide changes in which token comes first. At 16K on Glimmer, Q8 keys and Q4 values changed 107 of 4,092 predictions relative to F16. Reversing the formats changed 177. Both mixed settings used 342.06 MiB of context buffers in the scorer.

[Compare Q8 and Q4 on both sides](uniform.md) · [Settings CSV](../../docs/kv-precision/windows.csv) · [Scores for each passage](../../docs/kv-precision/passages.csv) · [Aggregate report](../../data/matched-report.json)

In the [first Glimmer and compact Qwen4 comparison](large.md), reversing Q8 keys and Q4 values changed perplexity by less than 0.1% on each model. We tested short passages. A fair comparison with a longer window needs the same words at the end of both windows.

## Design

We chose this follow-up after the 2,048-token experiment. It reuses the same two GGUFs and WikiText-2 test split. The new comparison is exploratory and the text can overlap earlier studies.

1. For each model, tokenize the test file once per run with its own tokenizer. Take four consecutive 16,384-token passages from the start. Give the model either the entire passage or just its final 2,048 tokens. For models with an automatic beginning-of-sequence token, replace the first token of each window with it as in llama-perplexity b13638. Reset the context between passages.
2. Ask for the final 1,024 rows of scores in both conditions. Score each row against the next token, discarding the last row because its target sits outside the window. This gives the same 1,023 target positions per passage in both conditions. Verify every position and target before comparing results. Each model contributes 4,092 distinct predictions per setting.
3. For each window, compare F16 keys and values, Q8_0 keys with Q4_0 values and the reverse. Use four CPU threads, one sequence, Flash Attention, 512-token batches, 128-token microbatches, the standard attention rotation and no weight repacking on b13638. Keep the two models separate.
4. Calculate the ratio of perplexity with Q8 keys to perplexity with Q8 values. Below 1 favors Q8 keys. The primary comparison divides this ratio at 16,384 by the same ratio at 2,048. Also report each passage, perplexity relative to F16 at the same length and the fraction of top predictions that differ from F16. For ties use the first vocabulary entry with the maximum score.
5. Check every cache allocation against the runtime log. Record peak resident memory for each process. Keep every completed setting and report failures or missing runs. Estimates from four passages cannot establish a general advantage, a change in chat quality or the ability to retrieve a particular fact from a long document.

## Why use a separate scorer?

The default [llama-perplexity path](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/tools/perplexity/perplexity.cpp#L464-L619) scores the second half of a chunk. Increasing the window also changes which targets it scores. The [small CPU scorer](kv_suffix.cpp) fixes the length of the scored ending. It uses the public llama.cpp API and processes each batch before decoding the next. It never keeps a full window of vocabulary scores.

The [separate proposal to stream llama-perplexity](https://github.com/ggml-org/llama.cpp/pull/34900) by animeshpthk motivated the memory comparison. This experiment uses the unmodified b13638 libraries and the standalone scorer here. The proposal is unnecessary for this test.

Before starting the matched windows, we used the first 2,048 tokens of each file’s test text as a check. With F16 cache, the standalone scorer reproduced the first reading from stock llama-perplexity to all four displayed decimal places on both models. It gave 6.2970 on Glimmer and 5.6555 on Qwen4, with 1,023 predictions each. These checks cover one short passage per model.

## Run on your own text

Use the [b13638 Linux CPU release](https://github.com/ggml-org/llama.cpp/releases/tag/b13638), a clean checkout of the same version for its C headers and a C++17 compiler. Set `LLAMA_SRC` to that checkout and `LLAMA_BIN` to the unpacked directory with the shared libraries. The commands below assume an x86-64 CPU with AVX2 and the Haswell backend.

```sh
bash tools/cache_study/build-suffix.sh "$LLAMA_SRC" "$LLAMA_BIN" ./kv-suffix
export LD_LIBRARY_PATH="$LLAMA_BIN"
export GGML_BACKEND_PATH="$LLAMA_BIN/libggml-cpu-haswell.so"
./kv-suffix "$MODEL" "$TEXT" q8_0 q4_0 2048 16384 4 4 1024 0 short.tsv
./kv-suffix "$MODEL" "$TEXT" q8_0 q4_0 16384 16384 4 4 1024 0 long.tsv
```

Pass a GGUF or the first shard, a text file, the two cache formats, context length, passage length, passage count, thread count, output rows per passage, repacking flag (0 or 1) and a new TSV path. The file must have at least 65,536 tokens for the example. For a smaller test, choose a shorter span with enough text. The maximum text file size is 64 MiB. Use plain text without inline control tokens. **Keep the TSV files private.** They include the target and predicted token IDs, positions and negative log probabilities.

## Reproduce both grids

The [input manifest](large_inputs.json) specifies all three GGUF files, the test text and runtime. See [the earlier method](large.md#files) for download links. Set `GLIMMER` to the IQ3_XXS text GGUF and `QWEN_FIRST` to the first of the compact pair. Use Python 3.11 or later on Linux.

```sh
python3 tools/cache_study/matched.py --glimmer "$GLIMMER" --qwen4 "$QWEN_FIRST" \
  --runtime "$LLAMA_BIN" --text "$TEXT" --binary ./kv-suffix --out ./matched-runs
python3 tools/cache_study/matched.py --check --out ./matched-runs
```

The runner reads the local files and checks their hashes. It downloads nothing. The second command rechecks the completed records and recomputes the summary. Only the aggregate report is intended for sharing. A stopped run with an incomplete log needs inspection. If a run ended cleanly between settings, add `--resume` to the first command.

## Where the context memory goes

The scorer sets `swa_full = true` in the b13638 C API. The command-line equivalent is `--swa-full`. The usual llama.cpp CLI default is false. These policies allocate different amounts of memory for Glimmer’s 39 sliding-window layers at 16K. Both retain a 2,048-token attention window. With compact storage, the runtime reserves 2,048 plus 128 positions and pads to 2,304. The other 13 layers always have 16,384 positions.

| Glimmer at 16K | Full buffers used for scoring | Default CLI buffers |
| --- | ---: | ---: |
| F16 | 832.00 MiB | 295.75 MiB |
| Q8 | 446.06 MiB | 161.18 MiB |
| Q8 keys and Q4 values, or the reverse | 342.06 MiB | 124.21 MiB |
| Q4 | 238.06 MiB | 87.24 MiB |

The buffer totals include KV, rotation and recurrent state where used. They exclude the weights and computation buffers. The default CLI column is a memory plan. We did not score the compact configuration separately. At 2K on Glimmer and at both lengths on Qwen4, the allocations were the same under both policies.

Process peak is a separate measurement from Linux `wait4`. At 16K on Qwen4, the Q4 context buffers were 282.34 MiB smaller than F16, yet the Q4 run peaked at 15.45 GiB and F16 at 14.08 GiB. Model pages also count toward this peak. One observation per setting cannot isolate what caused the difference.

### Check the allocations

With the environment used for the scorer above, use the same files or matching local copies. The planner reads the GGUF metadata without allocating weights. It checks all nine format pairs, both lengths and both storage policies for each model.

```sh
bash tools/cache_study/build-matched-plans.sh "$LLAMA_SRC" "$LLAMA_BIN" ./matched-plans
./matched-plans "$GLIMMER" > glimmer.tsv
./matched-plans "$QWEN_FIRST" > qwen4.tsv
python3 tools/cache_study/check_layouts.py --glimmer glimmer.tsv --qwen4 qwen4.tsv
```

All 72 allocations agreed with [the saved layouts](../../data/matched-layouts.json). The scorer’s logs confirm the buffer sizes to the precision llama.cpp prints. The compact totals come from the separate planner.

## Verify the published tables

From the repository root, use Python 3.11 or later with PyArrow and Node.js 20 or later. These checks use the aggregate reports and do not need the weights.

```sh
python3 tools/cache_study/matched_results.py
python3 tools/cache_study/wino_results.py
node --test tests/kv-precision.test.js
python3 tools/cache_study/precision_page.py --offline kv-precision.html
```

The first command verifies the scorer, inputs, group totals, paired counts, ratios, CSVs, Parquet records and browser data. The second checks the separate [WinoGrande study](wino.md). The last command writes a single file with scripts, fonts and three CSVs. It refuses to overwrite an existing file.
