# How small can the KV cache go?

[Try the settings](https://paul-cch.github.io/which-gguf/kv-cache/#precision) · [33 additional runs](../../data/cache-controls.csv) · [Original grid](../../data/mixed-cache.csv) · [Study plan before the follow-up](https://github.com/paul-cch/which-gguf/blob/54d0d21257f4703867e06e17688fded7002d26c2/tools/cache_study/controls.md)

On two small Qwen files, Q8_0 keys with Q4_0 values cut the KV buffer by 59.4% while keeping perplexity within 2% of F16. On SmolLM2, Q5_0 keys with Q4_0 values cut it by 68.8%. These were the smallest buffers that met the cutoff among 14 settings per file. All three used the default attention rotation.

| Q4_K_M file | Keys / values | F16 PPL | Selected PPL | F16 KV MiB | Selected KV MiB | Total context MiB |
|---|---|---:|---:|---:|---:|---:|
| Qwen2.5 0.5B Instruct | Q8_0 / Q4_0 | 12.3161 | 12.5293 | 24 | 9.75 | 10.50 |
| Qwen3 0.6B | Q8_0 / Q4_0 | 15.8011 | 15.8711 | 224 | 91 | 93.1875 |
| SmolLM2 135M Instruct | Q5_0 / Q4_0 | 14.7496 | 14.9300 | 45 | 14.0625 | 15 |

Lower perplexity means higher average log probability for the text. Compare settings within each row. Total context includes rotation matrices. Weights and compute buffers cost extra. These are short CPU runs on the same passages we used to select the models. The 2% cutoff describes this table. It cannot tell you what you will notice in a chat.

## Can four-bit keys do better for the same memory?

With Q4_0 values, IQ4_NL and Q4_0 keys used the same number of bytes. IQ4_NL gave lower overall perplexity on each file. None of the three reached the 2% cutoff. Even the largest drop, on Qwen2.5, left perplexity over six times the F16 reading.

| Model | Q4_0 keys | IQ4_NL keys | Passages favoring IQ4_NL |
|---|---:|---:|---:|
| Qwen2.5 | 119.1650 | 78.8299 | 5 of 8 |
| Qwen3 | 65.9007 | 64.9008 | 4 of 8 |
| SmolLM2 | 15.3351 | 15.1131 | 7 of 8 |

## What if I disable attention rotation?

With Q4_0 keys and F16 values, disabling rotation reduced perplexity on Qwen2.5 and raised it on Qwen3 and SmolLM2. Both Qwens still scored much worse than F16. F16/F16 gave the same final reading to four decimal places with the switch on and off for all three files.

| Model | Default rotation | Rotation disabled | Passages favoring disabled |
|---|---:|---:|---:|
| Qwen2.5 | 112.6215 | 59.8406 | 6 of 8 |
| Qwen3 | 62.9994 | 244.0235 | 0 of 8 |
| SmolLM2 | 15.1896 | 16.2309 | 0 of 8 |

All 33 additional settings completed. They scored 270,072 predictions in total and reused the same positions across settings for each file. Passage counts use the [rounding intervals](mixed.md) for cumulative readings.

## Reproduce the results

To check the released records, install the [data dependencies](../requirements.txt) and run these commands from the repository root. They read no model weights.

```sh
python3 tools/cache_study/control_results.py
python3 -m unittest tests.test_cache_controls
```

For a new measurement, prepare the [six original files, corpus and runtime](README.md#reproduce). Set `LLAMA_LIB_DIR` to the official b13638 Linux CPU release directory. Use a fresh output directory to avoid mixing runs.

```sh
mkdir -m 700 ./repeat
python3 tools/cache_study/mixed.py --runtime "$LLAMA_LIB_DIR" --out ./repeat/trace
python3 tools/cache_study/controls.py --runtime "$LLAMA_LIB_DIR" --out ./repeat/controls
python3 tools/cache_study/control_results.py --logs ./repeat
```

The last command checks the original and additional readings against the published values. Hardware differences can change the last digits. Keep the raw logs private. They can contain local paths.

## Original questions and protocol

This follow-up uses the same files and text as the [nine-setting grid](mixed.md). I chose it after seeing that grid for SmolLM2 135M Instruct, Gemma 3 270M IT, Qwen3 0.6B and Qwen2.5 0.5B Instruct. The other two grids were still running. All results below will be exploratory. The same test tokens appear in each comparison.

On Qwen2.5 0.5B Instruct, changing just the keys from F16 to Q4_0 raised perplexity from 12.3161 to 112.6215. Changing just the values gave 12.3758. On Qwen3 0.6B the three readings were 15.8011, 62.9994 and 15.9452. SmolLM2 135M Instruct has the same 64-element attention heads as the smaller Qwen and showed a much smaller change. Use these three models for both checks.

### What can a user try at the same memory cost?

The [llama.cpp block layouts](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/ggml/src/ggml-common.h) store 32 Q4_0 or IQ4_NL numbers in 18 bytes. They use different sets of levels. Keep Q4_0 values and change only the keys to IQ4_NL. Compare the resulting perplexity to Q4_0/Q4_0 and confirm that the KV buffers match in size. Also try IQ4_NL on both sides.

At slightly higher memory costs, try Q4_1, Q5_0 and Q5_1 keys, each with Q4_0 values. Report every setting, including any that fail. For each model, identify the smallest measured KV allocation among the default-rotation settings with perplexity at most 1.02 times that model’s F16/F16 reading. Include all nine original settings. Two percent is a descriptive cutoff for this table. It says nothing about the difference a person might notice.

### Does disabling llama.cpp’s attention rotation change the result?

[This build](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/src/llama-kv-cache.cpp#L393-L461) can apply a Hadamard transform when it quantizes keys or values. The default rotation sizes for Q4_0 keys were 64 for SmolLM2 and Qwen2.5, and 128 for Qwen3. The value rotation size was 64. F16 skipped the transform.

Set `LLAMA_ATTN_ROT_DISABLE=1` for six settings on each model. Check for zero rotation sizes in each log. Test Q4_0/F16 and F16/Q4_0 to isolate a single quantized side. Repeat Q8_0/Q4_0, Q4_0/Q8_0 and Q4_0/Q4_0. Run F16/F16 as a control. Compare each reading with the original setting. The main comparison is Q4_0/F16. If the F16 control moves, report it.

Use the official b13638 Linux CPU evaluator, two threads, Flash Attention, 512/128 batches and eight 2,048-token chunks throughout. Keep CPU repacking enabled. This adds 33 runs of 8,184 next-token predictions. The rotation switch changes both sides when both are quantized. The experiment cannot isolate an implementation defect or establish how the settings work on other hardware.
