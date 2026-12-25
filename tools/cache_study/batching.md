# Does batching change the effect of a smaller KV cache?

With Qwen4 35B A3B, switching the KV cache from F16 to Q4_0 changed the choice on **111 of 1,267** WinoGrande questions. The net score fell by 17. On a smaller check we kept the cache at F16 and ran one sentence at a time. Two of the first 24 choices changed, one in each direction. That prompted this follow-up.

## First run

These are the [measured counts](../../data/winogrande-cache.json) for one [compact UD-IQ2_XXS conversion](https://huggingface.co/paulccg/Qwen4-35B-A3B-Engram-GGUF/tree/a20944f55e6a5371e9e8ba8584f52cdace9a4ae0). We used the [original protocol](https://github.com/paul-cch/which-gguf/blob/cf840be93df4efa62ab5d3467c11d5db432bea30/tools/cache_study/wino.md), four CPU threads and llama.cpp b13638. Up to eight independent sentences of the same length shared a batch.

| Cache | Correct | Accuracy | Changed vs F16 | Gained | Lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| F16 | 910 | 71.82% | 0 | 0 | 0 |
| Q8_0 | 898 | 70.88% | 100 | 44 | 56 |
| Q4_0 | 893 | 70.48% | 111 | 47 | 64 |

Q4_0 and Q8_0 differed on 95 questions. Q4_0 gained 45 and lost 50 relative to Q8_0. There were no ties. Each answer comes from scoring one shared sentence ending after two possible prefixes. We used the complete validation split. It measures short text completions. A long chat could behave differently.

## Follow-up plan

We chose this comparison **after seeing the first run**. Use all 1,267 questions again. Keep the same input IDs, scorer binary, GGUF files, cache rotation, Flash Attention, CPU backend, thread count and format order within each of the six groups. Each sequence gets 256 positions. Reduce the maximum number of sequences from eight to one. The total context falls from 2,048 to 256 positions. This changes batch shapes and memory layout together. It does not isolate a particular numerical operation.

1. For each cache, compare the decisions in the two layouts on identical questions. Count choices that turn correct, choices that turn incorrect and ties.
2. Within each layout, compare Q4_0 against F16. Which questions change in both layouts? Count gains in both, losses in both, changes in opposite directions and changes in just one layout. Report Q8_0 against F16 and Q4_0 against Q8_0 the same way.
3. Check repeated measurements separately. Compare the first 24 serial F16 answers with the earlier serial check. Rerun the first batched F16 group of 212 questions once. Report identical margins, changed answers and the largest absolute shift in the log probability difference. Keep repeats out of the main totals.

Report overall counts and all six groups. The questions can be related, so treat the counts as descriptive. Differences between the two layouts cannot be subtracted from the cache comparison like an error rate.

## Reproduce

Complete [the original run](wino.md#run-it-locally) first and retain its private folder, including its logs and score files. Use the same environment, binary and inputs.

```sh
python3 tools/cache_study/batching.py --model "$QWEN_FIRST" --runtime "$LLAMA_BIN" \
  --binary ./wino-score --csv wino-input/winogrande-debiased-eval.csv \
  --baseline ./wino-private --out ./single-private
python3 tools/cache_study/batching.py --check \
  --csv wino-input/winogrande-debiased-eval.csv \
  --baseline ./wino-private --out ./single-private
```

The second command checks the old and new records without loading the weights. The new `report.json` records the original report’s SHA-256, the 19 extra runs, the comparisons and zero-based row IDs. Keep the local folders private. They contain the prompts and individual scores. After a clean stop between runs, add `--resume` to the first command. Check any partial files before resuming.
