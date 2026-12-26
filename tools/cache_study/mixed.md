# Q8 keys or Q8 values?

## Results

**[What changes in the answers?](choices-mixed.md)** Swapping Q8 between keys and values changed 99 of 1,267 choices on Qwen4 and 72 on Muse Glimmer. The passage test below measures perplexity.

[Explore the measurements](https://paul-cch.github.io/which-gguf/kv-cache/) · [All 54 runs](../../data/mixed-cache.csv) · [Test your own model](#test-a-local-file) · [Plan memory for larger models](https://paul-cch.github.io/which-gguf/kv-cache/#budget)

**Q8 keys and Q4 values gave lower perplexity than the reverse on five of the six models.** On Qwen2.5 0.5B Instruct, the two readings were 12.53 and 114.87. On Qwen3 0.6B, they were 15.87 and 62.48. Both comparisons went the same way on all eight passages. The difference on Gemma 3 270M IT was 0.0098, and Qwen3.5 0.8B had a slightly lower reading with Q4 keys.

The [plan for this comparison](https://github.com/paul-cch/which-gguf/blob/7617ac8871e01b174a5089fd3967a0047cfe3299/tools/cache_study/mixed.md) specified perplexity with Q8 keys divided by perplexity with Q4 keys, holding the combined KV size constant. A ratio below 1 favors Q8 keys. The passage column gives counts where Q8 keys scored lower, higher or too close to tell after rounding. The last three columns use each model’s F16/F16 reading as the denominator.

| Model | Mixed context, MiB | Q8/Q4 ÷ Q4/Q8 | Lower / higher / unresolved¹ | F16/Q4 | Q4/F16 | Q4/Q4 |
|---|---:|---:|---:|---:|---:|---:|
| SmolLM2 135M Instruct | 19.2188 | 0.9725 | 8 / 0 / 0 | 1.005× | 1.030× | 1.040× |
| Gemma 3 270M IT | 11.7891 | 0.9998 | 5 / 3 / 0 | 1.002× | 1.019× | 1.033× |
| Qwen3 0.6B | 93.1875 | 0.2540 | 8 / 0 / 0 | 1.009× | 3.987× | 4.171× |
| Qwen2.5 0.5B Instruct | 10.5000 | 0.1091 | 8 / 0 / 0 | 1.005× | 9.144× | 9.676× |
| Qwen3.5 0.8B | 30.6094 | 1.0036 | 2 / 6 / 0 | 1.009× | 1.007× | 1.011× |
| Gemma 3 1B IT | 16.8594 | 0.9867 | 3 / 5 / 0 | 1.000× | 1.029× | 1.020× |

¹ The stock tool reports cumulative perplexity to four decimals. To recover the interval for passage `n`, divide reading `n` raised to power `n` by reading `n−1` raised to power `n−1`. We allow one unit in the last displayed decimal in both directions. Overlapping intervals count as unresolved. These bounds describe display precision only.

Both large increases from the [8K study](README.md) exceeded the preselected 2× threshold again at 2K with Q4 on both sides. Changing only the keys from F16 to Q4 reproduced most of the increase on those two models. Changing only the values kept both within 1% of their references. The six models include several from the same family. A lower perplexity on these passages does not establish a general improvement in chat or coding quality.

### Full grid

Each cell is perplexity for 8,184 next tokens on a single Q4_K_M file. All 54 settings ran, for 441,936 predictions in total. The first format is the key cache. F16, Q8 and Q4 here mean `f16`, `q8_0` and `q4_0`. Lower is better for the same model and text.

| Model | F16/F16 | F16/Q8 | F16/Q4 | Q8/F16 | Q8/Q8 | Q8/Q4 | Q4/F16 | Q4/Q8 | Q4/Q4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SmolLM2 135M Instruct | 14.7496 | 14.7620 | 14.8172 | 14.7480 | 14.7674 | 14.8079 | 15.1896 | 15.2263 | 15.3351 |
| Gemma 3 270M IT | 39.5751 | 39.6188 | 39.6498 | 39.7085 | 39.3788 | 39.8076 | 40.3305 | 39.8174 | 40.8976 |
| Qwen3 0.6B | 15.8011 | 15.8353 | 15.9452 | 15.7551 | 15.8158 | 15.8711 | 62.9994 | 62.4840 | 65.9007 |
| Qwen2.5 0.5B Instruct | 12.3161 | 12.3169 | 12.3758 | 12.5246 | 12.5098 | 12.5293 | 112.6215 | 114.8742 | 119.1650 |
| Qwen3.5 0.8B | 13.7777 | 13.7807 | 13.8950 | 13.7630 | 13.8057 | 13.9035 | 13.8705 | 13.8537 | 13.9332 |
| Gemma 3 1B IT | 19.7604 | 19.7776 | 19.7574 | 19.7464 | 19.7755 | 19.7571 | 20.3335 | 20.0225 | 20.1577 |

### What counts toward context memory?

At 2K, both mixed settings on Qwen2.5 0.5B Instruct used 9.75 MiB of KV data and 0.75 MiB of rotation matrices. On Qwen3 0.6B the same settings used 91 MiB of KV data and 2.1875 MiB of rotations. The CSV separates these terms and any recurrent state. The [18 loaded checks](../../data/mixed-loaded.csv) compare the F16 baseline and both mixed settings with full GGUF files on all six models.

The same swap can cost different amounts on other models. Of 14,972 build and context combinations with mixed formats, 608 across 76 builds changed their context allocation. At 128K, Q8 keys and Q4 values use 160 MiB more than the reverse for Qwen4 35B, and 64 MiB more for NemoChonk Nano. The [89,832 mixed CPU plans](../../data/cache_mixed_plans.parquet) cover 2,135 builds with six different pairs. The other 50 builds accept matching formats only in the pinned planner. These are buffer estimates.

### Test a local file

Use [kv_check.py](kv_check.py) with Python 3.10 or later, a local GGUF, your own text and `llama-perplexity` on your PATH. For a split GGUF, pass the first part and keep the others alongside it. The default compares F16/F16 and the two mixed settings. Add `--grid` for all nine. This example asks for at least 16,384 tokens of text.

```sh
python3 tools/cache_study/kv_check.py "$MODEL" "$CORPUS" --context 2048 --chunks 8 --threads 2
```

### Verify without downloading weights

With [PyArrow installed](../requirements.txt), run these commands from the repository root. They check the raw CSV against the Parquet and browser tables, then compare every memory plan to the compact index and the loaded controls.

```sh
python3 tools/cache_study/mixed_results.py
python3 tools/cache_study/plan_export.py
python3 -m unittest tests.test_mixed_cache
node --test tests/mixed-cache.test.js
```

To reconstruct the plans from the weight-free templates, [build the pinned planner and scanner](../mtp/README.md) and use a new output directory. With Playwright and Chromium installed, the last command repeats the browser comparison. It matched all 46,032 original and 89,832 additional plans, using the recorded browser weight sizes where they differ from Linux.

```sh
python3 tools/cache_study/plan_grid.py --out ./mixed-plans
python3 tools/cache_study/plan_export.py --native ./mixed-plans/plans.json
python3 tools/offline.py
python3 tools/mtp/check_web.py --page dist/check-gguf.html \
  --mixed ./mixed-plans/plans.json --out ./mixed-plans/web.json
```

The perplexity measurements use [the original six model files and test corpus](README.md#reproduce). To rerun them, point `--runtime` at the directory containing the official b13638 Linux x86-64 executable and libraries. Use a fresh path for the private logs. The script checks the hashes of the evaluator, backend and inputs. It uses two threads and runs all 54 combinations, which took hours on our CPU.

```sh
python3 tools/cache_study/mixed.py --runtime "$LLAMA_LIB_DIR" --out ./mixed-logs
python3 tools/cache_study/mixed_results.py --logs ./mixed-logs
```

The second command checks the results against the published tables, including the final digits. A new machine can give different readings. Only use `--write` on a separate copy of the repository when rebuilding the tables for your own experiment.

## Original study design

We chose these comparisons before measuring the 2K grid. The original 8K experiment used the same WikiText-2 test split and checkpoint files, so the texts can overlap.

### Why run this check?

At 8K context, a Q4_0 cache gave **11.30 times** the reference perplexity for Qwen2.5 0.5B Instruct and **5.22 times** for Qwen3 0.6B. Qwen3.5 0.8B gave **1.012 times** its own reference. The reference for each model used Q4_K_M weights and an F16 cache. The [576 aggregate rows](../../data/cache-study.csv) have SHA-256 `7fa34a4ae026cde085fae6e3deabf549c60ef9d7762a7fb054ffdb3483fa5859`.

The first experiment changed the formats of keys and values together. The next one changes them independently. We want to know whether the two large jumps also appear with a stock evaluation tool and shorter contexts, and whether either mixed cache avoids them.

## Protocol

1. Keep all six Q4_K_M files from the original experiment. Keep the same pinned WikiText-2 test split and the original file hashes. Use [llama.cpp b13638](https://github.com/ggml-org/llama.cpp/releases/tag/b13638), the official Linux x86-64 CPU binaries and Haswell backend, with Flash Attention, 2 threads, batch 512, microbatch 128 and a single sequence. Keep CPU repacking enabled.
2. Run each of F16, Q8_0 and Q4_0 for keys crossed with the same three formats for values. This gives nine settings per model and 54 runs. Report failures or unsupported combinations separately.
3. Use the first eight consecutive chunks of 2,048 tokens in the default perplexity mode. The [stock evaluator](https://github.com/ggml-org/llama.cpp/blob/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098/tools/perplexity/perplexity.cpp#L442-L650) tokenizes the full file, clears the cache between chunks and handles BOS. In each chunk it starts with the logits at index 1,024 and scores the following 1,023 tokens. This gives 8,184 next-token predictions per setting.
4. Record the cumulative PPL readings and the final reported PPL. Divide final PPL by that model’s F16/F16 result. The primary comparison is **Q8_0 keys with Q4_0 values versus Q4_0 keys with Q8_0 values**. Divide the first perplexity by the second. A ratio below one favors keeping more precision in the keys on this sample. Compare each single Q4_0 change to F16/F16 and show the full grid.
5. For the two models with the largest original effects, report whether Q4_0/Q4_0 still exceeds twice the reference perplexity on this shorter test. Show the magnitude for every model. A smaller increase or one in the opposite direction is also a result. We will not infer statistical independence across tokens or models.

Do not use these results as a measure of chat quality, speed, larger models or other backends. Lower perplexity means higher geometric mean probability assigned to the actual next tokens. It need not agree with distance to a reference distribution.

## Example

Follow the [input instructions](README.md#reproduce) for the existing verified checkpoints and the test file. Set `MODEL` to a Q4_K_M file and `CORPUS` to the raw test file.

```sh
llama-perplexity --offline -m "$MODEL" -f "$CORPUS" --fit off -ngl 0 -fa on \
  -t 2 -tb 2 -c 2048 -b 512 -ub 128 --verbosity 4 --chunks 8 -ctk q8_0 -ctv q4_0
```

Check the formats of the loaded cache in the startup log. If a browser or terminal shows a shortened number, use the four decimals from the final estimate for the comparison.
