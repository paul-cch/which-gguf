# Which side of the KV cache matters more on Glimmer and Qwen4?

[Compare all nine settings](https://paul-cch.github.io/which-gguf/kv-cache/#large) · [CSV](../../data/large-cache.csv) · [Parquet](../../data/large_cache.parquet) · [Original study plan](https://github.com/paul-cch/which-gguf/blob/b8400062cbc73e08997939d8db1d9d5cbf2a5cf7/tools/cache_study/large.md)

Changing which side of the cache got eight bits moved perplexity by less than 0.1% on both files. Q8 keys did slightly better on Glimmer and Q8 values did slightly better on Qwen4. On each file the two settings split the four passages evenly. Each passage contributed 1,023 predictions.

| File | Q8 keys, Q4 values | Q4 keys, Q8 values | First ÷ second | Context difference |
|---|---:|---:|---:|---:|
| Glimmer 30B IQ3_XXS | 7.0765 | 7.0820 | 0.99922 | 0 MiB |
| Qwen4 35B compact UD-IQ2_XXS | 6.7781 | 6.7715 | 1.00097 | +2.5 MiB |

On Glimmer the two mixed settings took 46.3125 MiB each. Qwen4 stores 50% more key elements than value elements here. Q8 keys cost 89.8125 MiB in total, versus 87.3125 MiB with Q8 values. These figures include rotation and recurrent state. Weights and compute buffers cost extra.

In the [six-model study](mixed.md), reversing these settings raised perplexity ninefold on Qwen2.5 0.5B Instruct. That result would have been a poor guide to this compact Qwen4 file. A short sample also cannot rule out problems on a longer conversation.

## All 18 results

| Keys | Values | Glimmer PPL | Context (MiB) | Qwen4 PPL | Context (MiB) |
|---|---|---:|---:|---:|---:|
| F16 | F16 | 7.0605 | 104 | 6.7555 | 113.0938 |
| F16 | Q8_0 | 7.0614 | 80.4375 | 6.7213 | 103.875 |
| F16 | Q4_0 | 7.0623 | 67.4375 | 6.7580 | 98.875 |
| Q8_0 | F16 | 7.0636 | 82.875 | 6.7324 | 104.0312 |
| Q8_0 | Q8_0 | 7.0580 | 59.3125 | 6.7415 | 94.8125 |
| Q8_0 | Q4_0 | 7.0765 | 46.3125 | 6.7781 | 89.8125 |
| Q4_0 | F16 | 7.1083 | 69.875 | 6.7337 | 96.5312 |
| Q4_0 | Q8_0 | 7.0820 | 46.3125 | 6.7715 | 87.3125 |
| Q4_0 | Q4_0 | 7.1062 | 33.3125 | 6.7582 | 82.3125 |

All 18 runs finished. The 73,656 predictions include the same 4,092 positions repeated nine times per model. Compare perplexity within a model. Lower means a higher geometric mean probability for the text. A value below the F16 reading on four passages gives little evidence of a general improvement.

The [complete report](../../data/large-cache.json) includes the four cumulative readings from every run. The [exporter](large_results.py) checks the file and protocol identifiers, peak memory, each KV allocation and the exact sum of the context components. To recover the comparison on each passage, we used the [same rounding bounds](mixed.md) as in the smaller study.

```sh
python3 tools/cache_study/large_results.py
python3 -m unittest tests.test_large_results
```

These two checks use the saved results. They need PyArrow and no model weights. To recreate the tables from a fresh run, add `--report ./cache-runs/report.json --write` to the first command.

## Study design

In the small-model [cache experiment](mixed.md) two Qwen checkpoints gave much lower perplexity with Q8 keys and Q4 values than with the opposite settings. Other small models showed much less difference. Does the order matter on these two larger files?

This is an exploratory follow-up. We chose the models after seeing the first four complete grids and part of the fifth, before running either large grid. Both checkpoints were already on the test machine. They have different attention designs and different weight formats. A comparison within a file can tell us what changing the cache did on that file. Comparing the two files cannot tell us what increasing parameter count does.

## Files

* [Muse Glimmer 1.5 30B IQ3_XXS](https://huggingface.co/magnitudedev/Muse-Glimmer-1.5-30B-GGUF/tree/a0b873f58bfa56735dbf948ca50f84178e1c7754/IQ3_XXS) from magnitudedev. Use the text model alone.
* [Qwen4 35B A3B UD-IQ2_XXS](https://huggingface.co/paulccg/Qwen4-35B-A3B-Engram-GGUF/tree/a20944f55e6a5371e9e8ba8584f52cdace9a4ae0/UD-IQ2_XXS) with our [compact PTQ1_0 table](../engram/README.md). Together the two parts take 15.23 GiB. Keep this table for every comparison. The original Unsloth pair has a different second file.
* The same raw WikiText-2 test split as in the [small-model study](README.md#sampling-and-scoring). Some of these passages may have appeared in earlier tests.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| Glimmer IQ3_XXS | 11,285,113,248 | `f2e16f3fdda411b990fb04526c3515382f00a2fe6e30a0e3bfeeebdb2afc8f98` |
| Qwen4 part 1 | 11,876,524,128 | `a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b` |
| Qwen4 part 2 | 4,480,100,544 | `fc257e067629de876bbaa2c16ffc64de77b9eb09be0f6f7409970218ddbd46d8` |
| `wiki.test.raw` | 1,290,590 | `173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08` |

## Method

1. Use [llama.cpp b13638](https://github.com/ggml-org/llama.cpp/releases/tag/b13638), the Linux x86-64 CPU release and Haswell backend, four threads, Flash Attention, default attention rotation, a single sequence, batch 512 and microbatch 128. Disable CPU weight repacking to reduce memory use. Run the stock `llama-perplexity` in default mode with no vision input or draft model.
2. Use the first four consecutive 2,048-token chunks. The [evaluator](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/tools/perplexity/perplexity.cpp#L442-L650) clears the cache for each chunk. Each contributes 1,023 scored next tokens, giving 4,092 predictions per setting. The two tokenizers may put the chunk boundaries in different places.
3. Cross F16, Q8_0 and Q4_0 keys with the same three value types. First run F16/F16, Q8_0/Q4_0, Q4_0/Q8_0, Q4_0/F16 and F16/Q4_0 on Glimmer, then Qwen4. Finish with Q8_0/Q8_0, Q4_0/Q4_0, Q8_0/F16 and F16/Q8_0 on each in the same model order. This gives 18 runs and 73,656 predictions including repeats across settings.
4. Save all four cumulative readings. For the primary comparison divide final perplexity for Q8_0/Q4_0 by that for Q4_0/Q8_0, keys first. Below 1 favors higher precision in the keys on that sample. Report every setting relative to F16/F16, including each single change to Q4_0. Record the KV buffers separately from the whole context. The two mixed settings may use different amounts of memory.
5. Keep all completed cases. Report unsupported formats, failed runs and any omissions if available memory, storage or time runs out. Keep the two models separate and make no assumption that tokens are independent. This measures next-token prediction on short English passages. It cannot establish chat quality, long-context performance or what happens on other builds or hardware.

To check one of these files with the [local tool](local.md), set `MODEL` to the GGUF or the first shard and `TEXT` to the test file. The tool uses a different run order when you ask for all nine pairs.

```sh
python3 tools/cache_study/kv_check.py "$MODEL" "$TEXT" \
  --grid --context 2048 --chunks 4 --threads 4 --no-repack
```

## Replay both grids on Linux

Use Python 3.11 or later with the standard library. Select the directory containing the extracted b13638 CPU binaries and shared libraries. The runner checks the [pinned hashes](large_inputs.json) of both models, the test file and the runtime before any inference. This reads about 28 GB from disk. It downloads nothing. The output directory must be new.

```sh
python3 tools/cache_study/large.py --glimmer "$GLIMMER" --qwen4 "$QWEN_FIRST" \
  --runtime "$LLAMA_BIN" --text "$TEXT" --out ./cache-runs \
  --min-free-gib 43 --min-ram-mib 1400
python3 tools/cache_study/large.py --check --out ./cache-runs
```

The example keeps the workstation’s free disk reserve. Adjust the reserve for your machine. The runner saves small local logs and checks them against the context plans. It rejects a change of input files, an unexpected cache format or a missing chunk. The reported KV sizes are rounded to two decimals per buffer. The context column uses the planner’s exact byte count and includes rotation and recurrent state where applicable.

The second command checks the saved logs and records without running the models. After an interruption between settings, add `--resume` to the first command. An unfinished log without an exit record needs inspection. The runner will leave that log intact and will not repeat the run. Keep the directory private since the logs include local paths.
