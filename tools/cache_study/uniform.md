# What changes if both sides of the Qwen4 KV cache use four bits?

The [mixed-cache study](matched.md) compares Q8 keys and Q4 values with the reverse. It doesn’t tell you what happens if you use the same format throughout. That’s a common choice in llama.cpp. This follow-up compares `-ctk q8_0 -ctv q8_0` and `-ctk q4_0 -ctv q4_0` with F16 keys and values on the same tokens.

## Design

We chose this follow-up after the [short-window study](large.md). We’ve already seen those results, and the text can overlap. Treat the new estimates as exploratory.

1. Use the same [compact Qwen4 35B UD-IQ2_XXS pair](https://huggingface.co/paulccg/Qwen4-35B-A3B-Engram-GGUF/tree/a20944f55e6a5371e9e8ba8584f52cdace9a4ae0), WikiText-2 test split and scoring binary. Keep the CPU settings from [the matched protocol](matched.md#design). Use 2,048 and 16,384 tokens of context. Score the same 1,023 target positions at the end of each of four passages.
2. Before reusing the two F16 runs, check their logs, trace digests, target positions, settings and aggregate report. Match each new target token to F16. Keep all completed settings and disclose any failures.
3. At each length divide Q4/Q4 perplexity by F16 perplexity. The main comparison divides this ratio at 16K by the same ratio at 2K. Values above 1 mean Q4’s relative perplexity rose with more preceding text. Also show each ratio separately, the same comparison for Q8/Q8, the raw perplexities and each passage.
4. Count changed top predictions, including cases where one format is right and the other is wrong. Report the exact cache formats and runtime buffers. A changed prediction can leave both formats wrong. These positions share text and context, so treating them as independent trials would give misleading precision.

Q4_0 is llama.cpp’s block format. This test doesn’t measure NVFP4, coding performance, chat quality, retrieval, model speed or behavior on a GPU. It uses one compact weight conversion. Other weight formats can respond differently to cache compression.

## Reproduce the comparison

First [run the matched study](matched.md#reproduce-both-grids). Keep its private directory intact. Use the same shell variables and binary.

```sh
python3 tools/cache_study/uniform.py --model qwen4 --reference ./matched-runs \
  --glimmer "$GLIMMER" --qwen4 "$QWEN_FIRST" --text "$TEXT" \
  --binary ./kv-suffix --runtime "$LLAMA_BIN" --out ./uniform-qwen4
python3 tools/cache_study/uniform.py --model qwen4 --reference ./matched-runs \
  --out ./uniform-qwen4 --check
```

The first command verifies the original input set, then scores four additional Qwen4 settings. The second reads existing results without loading the models. The runner also accepts `--model glimmer` with a separate output directory. Never combine scores across tokenizers. Keep the per-token traces private. Only share the aggregate report. If the run stopped cleanly between settings, add `--resume` to the first command. Check incomplete logs before continuing.
