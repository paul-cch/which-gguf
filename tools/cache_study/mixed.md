# Do compressed keys and values have different costs?

This follow-up was designed after seeing the [first experiment](README.md) and before running the comparisons below. It uses the official `llama-perplexity` executable, a different set of positions and a full grid of cache settings. The experiment reuses the WikiText-2 test split and checkpoint files, so the two experiments can overlap in content.

## Why run this check?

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
