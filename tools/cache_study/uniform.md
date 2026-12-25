# Q4 or Q8 KV cache at 2K and 16K?

[Explore Qwen4 and Glimmer](https://paul-cch.github.io/which-gguf/kv-precision/) · [Save the offline viewer](https://github.com/paul-cch/which-gguf/releases/download/kv-precision-v1.0.0/kv-precision.html) · [Original Qwen4 plan](https://github.com/paul-cch/which-gguf/blob/5b020d22b007dc5fe273fb96ae2b5af8bf55a04d/tools/cache_study/uniform.md)

**Q8 and F16 got the same total right on Qwen4 at 16K. They disagreed 193 times.** Q8 gained 44 correct predictions and lost 44. In 105 other places both first choices were wrong. On Glimmer Q8 changed 76 predictions and got two more right overall. These are isolated observations on four passages per text model.

The two percentage columns show changes in perplexity relative to F16. Lower is better. The next column divides each model’s 16K perplexity ratio by its 2K ratio, using unrounded values. The last three counts compare the top prediction with F16 at 16K. Each run scored 4,092 positions.

| Text model | Cache | 2K | 16K | 16K ratio / 2K ratio | Changed | Gained | Lost |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4 35B A3B | Q8 | +0.316% | -0.317% | 0.993689 | 193 | 44 | 44 |
| Qwen4 35B A3B | Q4 | +0.205% | +0.062% | 0.998573 | 231 | 41 | 58 |
| Muse Glimmer 1.5 30B | Q8 | -0.114% | +0.174% | 1.002883 | 76 | 16 | 14 |
| Muse Glimmer 1.5 30B | Q4 | +0.641% | +0.822% | 1.001805 | 192 | 33 | 44 |

On Qwen4, the Q4 ratio fell slightly as the context grew. It fell in three of the four passages. On Glimmer the ratio rose in three passages. The same cache choice had different effects on these two files.

## Memory and predictions at 16K

| Text model | Cache | Context (MiB) | Perplexity | Correct | Process peak (GiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen4 35B A3B | F16 | 463.09 | 5.69328 | 2,448 | 14.08 |
| Qwen4 35B A3B | Q8 | 280.75 | 5.67521 | 2,448 | 15.70 |
| Qwen4 35B A3B | Q4 | 180.75 | 5.69679 | 2,431 | 15.45 |
| Muse Glimmer 1.5 30B | F16 | 832.00 | 5.59266 | 2,464 | 11.94 |
| Muse Glimmer 1.5 30B | Q8 | 446.06 | 5.60240 | 2,466 | 11.56 |
| Muse Glimmer 1.5 30B | Q4 | 238.06 | 5.63865 | 2,453 | 11.36 |

The process peak includes every resident page in the scorer. Smaller context buffers needn’t yield a smaller measured peak. Glimmer’s default CLI context allocation is smaller than the full buffer we scored. [Check both allocations](matched.md#where-the-context-memory-goes).

[Qwen4 report](../../data/uniform-report.json) · [Glimmer report](../../data/uniform-glimmer-report.json) · [All 20 settings](../../docs/kv-precision/windows.csv) · [Each passage](../../docs/kv-precision/passages.csv)

The [mixed-cache study](matched.md) compares Q8 keys and Q4 values with the reverse. It doesn’t tell you what happens if you use the same format throughout. That’s a common choice in llama.cpp. This follow-up compares `-ctk q8_0 -ctv q8_0` and `-ctk q4_0 -ctv q4_0` with F16 keys and values on the same tokens.

## Design

We chose this follow-up after the [short-window study](large.md). We’ve already seen those results, and the text can overlap. Treat the new estimates as exploratory.

1. Use the same [compact Qwen4 35B UD-IQ2_XXS pair](https://huggingface.co/paulccg/Qwen4-35B-A3B-Engram-GGUF/tree/a20944f55e6a5371e9e8ba8584f52cdace9a4ae0), WikiText-2 test split and scoring binary. Keep the CPU settings from [the matched protocol](matched.md#design). Use 2,048 and 16,384 tokens of context. Score the same 1,023 target positions at the end of each of four passages.
2. Before reusing the two F16 runs, check their logs, trace digests, target positions, settings and aggregate report. Match each new target token to F16. Keep all completed settings and disclose any failures.
3. At each length divide Q4/Q4 perplexity by F16 perplexity. The main comparison divides this ratio at 16K by the same ratio at 2K. Values above 1 mean Q4’s relative perplexity rose with more preceding text. Also show each ratio separately, the same comparison for Q8/Q8, the raw perplexities and each passage.
4. Count changed top predictions, including cases where one format is right and the other is wrong. Report the exact cache formats and runtime buffers. A changed prediction can leave both formats wrong. These positions share text and context, so treating them as independent trials would give misleading precision.

Q4_0 is llama.cpp’s block format. This test doesn’t measure NVFP4, coding performance, chat quality, retrieval, model speed or behavior on a GPU. We used one compact Qwen4 pair and one IQ3_XXS Glimmer file. Other weight formats can respond differently to cache compression.

## Extension to Glimmer

After the Qwen4 run, we repeated the same comparison on [Magnitude’s Glimmer IQ3_XXS file](https://huggingface.co/magnitudedev/Muse-Glimmer-1.5-30B-GGUF/tree/a0b873f58bfa56735dbf948ca50f84178e1c7754). We used the original Glimmer F16 references. The remote connection broke during the fourth Glimmer run. The first three had complete logs, exit codes, predictions and matching digests. The 16K Q4 run had no finished passage or exit code. We kept its incomplete log and empty trace separate, ran that setting again and checked the three completed records stayed byte-identical. All 20 settings are represented once, with 81,840 predictions in total.

## Reproduce the comparison

First [run the matched study](matched.md#reproduce-both-grids). Keep its private directory intact. Use the same shell variables and binary.

```sh
python3 tools/cache_study/uniform.py --model qwen4 --reference ./matched-runs \
  --glimmer "$GLIMMER" --qwen4 "$QWEN_FIRST" --text "$TEXT" \
  --binary ./kv-suffix --runtime "$LLAMA_BIN" --out ./uniform-qwen4
python3 tools/cache_study/uniform.py --model qwen4 --reference ./matched-runs \
  --out ./uniform-qwen4 --check
```

The first command verifies the original input set, then scores four additional Qwen4 settings. The second reads existing results without loading the models. For Glimmer, replace `--model qwen4` with `--model glimmer` and `./uniform-qwen4` with `./uniform-glimmer` in both commands. Never combine scores across tokenizers. Keep the per-token traces private. Only share the aggregate report. If the run stopped cleanly between settings, add `--resume` to the first command. Check incomplete logs before continuing.
