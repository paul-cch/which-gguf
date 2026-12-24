# Do mixed KV caches behave differently with more preceding text?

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
