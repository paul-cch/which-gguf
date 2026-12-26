# Should the extra bits go to keys or values?

**Qwen4 got 19 more answers right with Q8 keys. Muse Glimmer got eight more with Q8 values.** We changed only the key and value types within each GGUF and scored both possible endings on 1,267 short English questions. Neither result tells us which cache will work better in a long chat.

[Compare the two builds by question](https://paul-cch.github.io/which-gguf/kv-choices/#model=mixed-qwen4&cache=pair&with=mixed-glimmer) · [Get the offline reader](https://github.com/paul-cch/which-gguf/releases/tag/kv-choices-viewer-v1.2.0) · [Download all scores](../../docs/kv-choices/summary.csv)

When Q8 keys and Q8 values both fit, there’s little reason to choose between them on a memory budget. If only one side fits at Q8, the two commands below can use the same amount of cache space and give different answers.

| In llama.cpp | Key type | Value type |
| --- | --- | --- |
| `-ctk q8_0 -ctv q4_0` | Q8_0 | Q4_0 |
| `-ctk q4_0 -ctv q8_0` | Q4_0 | Q8_0 |

Check [the memory plan](https://paul-cch.github.io/which-gguf/kv-cache/#budget) first. Some models use different widths for keys and values. Equal cache size also leaves room for differences in compute memory.

## What changed when we moved Q8 from keys to values?

Read each row from **K8 V4** to **K4 V8**. A gain means the second setting got the question right and the first missed it. Each row has its own F16 run. The two memory figures cover only the reported KV buffers in the eight-slot test.

### Two larger models

| Model | Weights | F16 right | K8 V4 right | K4 V8 right | KV MiB in that order | Changed | Gained | Lost |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Qwen4 35B A3B](https://paul-cch.github.io/which-gguf/kv-choices/#model=mixed-qwen4&cache=pair) | UD-IQ2_XXS | 910 | 921 | 902 | 21.56 / 19.06 | 99 | 40 | 59 |
| [Muse Glimmer 1.5 30B](https://paul-cch.github.io/which-gguf/kv-choices/#model=mixed-glimmer&cache=pair) | IQ3_XXS | 1006 | 996 | 1004 | 42.25 / 42.25 | 72 | 40 | 32 |

Qwen4 gained 40 and lost 59 when we moved Q8 to the values. Its KV buffers fell from 21.56 to 19.06 MiB. Glimmer gained 40 and lost 32 with no change in KV size. We used the [same two weight builds as the longer passage test](large_inputs.json), four CPU threads and text only. Qwen4 used both parts of the UD-IQ2_XXS build with a reduced lookup table.

### Six small models with two weight files each

| Model | Weights | F16 right | K8 V4 right | K4 V8 right | KV MiB in that order | Changed | Gained | Lost |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [SmolLM2 135M](https://paul-cch.github.io/which-gguf/kv-choices/#model=mixed-smol-135-q4&cache=pair) | Q4_K_M | 675 | 677 | 656 | 18.28 / 18.28 | 231 | 105 | 126 |
| [SmolLM2 135M](https://paul-cch.github.io/which-gguf/kv-choices/#model=mixed-smol-135-q3&cache=pair) | Q3_K_M | 638 | 646 | 655 | 18.28 / 18.28 | 237 | 123 | 114 |
| [Gemma 3 270M](https://paul-cch.github.io/which-gguf/kv-choices/#model=mixed-gemma-270-q4&cache=pair) | Q4_K_M | 664 | 658 | 655 | 14.63 / 14.63 | 345 | 171 | 174 |
| [Gemma 3 270M](https://paul-cch.github.io/which-gguf/kv-choices/#model=mixed-gemma-270-q3&cache=pair) | Q3_K_M | 669 | 662 | 659 | 14.63 / 14.63 | 361 | 179 | 182 |
| [Qwen2.5 0.5B](https://paul-cch.github.io/which-gguf/kv-choices/#model=mixed-qwen25-05-q4&cache=pair) | Q4_K_M | 686 | 682 | 661 | 9.75 / 9.75 | 525 | 252 | 273 |
| [Qwen2.5 0.5B](https://paul-cch.github.io/which-gguf/kv-choices/#model=mixed-qwen25-05-q3&cache=pair) | Q3_K_M | 713 | 707 | 639 | 9.75 / 9.75 | 510 | 221 | 289 |
| [Qwen3 0.6B](https://paul-cch.github.io/which-gguf/kv-choices/#model=mixed-qwen3-06-q4&cache=pair) | Q4_K_M | 689 | 693 | 661 | 91.00 / 91.00 | 518 | 243 | 275 |
| [Qwen3 0.6B](https://paul-cch.github.io/which-gguf/kv-choices/#model=mixed-qwen3-06-q3&cache=pair) | Q3_K_M | 698 | 689 | 627 | 91.00 / 91.00 | 526 | 232 | 294 |
| [Qwen3.5 0.8B](https://paul-cch.github.io/which-gguf/kv-choices/#model=mixed-qwen35-08-q4&cache=pair) | Q4_K_M | 719 | 744 | 724 | 9.75 / 9.75 | 138 | 59 | 79 |
| [Qwen3.5 0.8B](https://paul-cch.github.io/which-gguf/kv-choices/#model=mixed-qwen35-08-q3&cache=pair) | Q3_K_M | 735 | 733 | 749 | 9.75 / 9.75 | 146 | 81 | 65 |
| [Gemma 3 1B](https://paul-cch.github.io/which-gguf/kv-choices/#model=mixed-gemma-1-q4&cache=pair) | Q4_K_M | 751 | 748 | 743 | 21.13 / 21.13 | 161 | 78 | 83 |
| [Gemma 3 1B](https://paul-cch.github.io/which-gguf/kv-choices/#model=mixed-gemma-1-q3&cache=pair) | Q3_K_M | 737 | 734 | 746 | 21.13 / 21.13 | 178 | 95 | 83 |

On [Qwen2.5 0.5B Q3_K_M](https://paul-cch.github.io/which-gguf/kv-choices/#model=mixed-qwen25-05-q3&cache=pair), both settings used 9.75 MiB. Of 510 choices that changed, 221 turned right and 289 turned wrong. Even two files from the same model can favor different settings. On [Qwen3.5 0.8B](https://paul-cch.github.io/which-gguf/kv-choices/#model=mixed-qwen35-08-q3&cache=pair&with=mixed-qwen35-08-q4), moving Q8 to values gained 16 correct answers with Q3_K_M weights and cost 20 with Q4_K_M weights.

### Controls and restarts

We repeated the first 24 questions with F16 one sentence at a time. Qwen4 changed two decisions. The other 13 builds kept all 24. We saw no exact ties in the main comparisons. The [separate batching test](batching.md) shows why a change of one or two answers is hard to interpret.

The F16 scores matched the [uniform-cache study](choices-viewer.md) on every build, both overall and in each of the six groups. We could reconstruct the original F16 answer in both studies for 96 Qwen4 questions and 68 Glimmer questions. Those answers matched. Across the twelve smaller builds, all 2,906 comparable decisions also matched. We cannot check decisions that neither report records.

The mixed and uniform Glimmer runs each reached a time limit after nine complete passes. We checked the saved passes against the same inputs, scorer and settings, then finished the remaining ten passes in each run. Each final report contains six groups in three cache settings and one serial F16 check. We discarded any incomplete pass.

## Look up one build

[Open the mixed table](https://huggingface.co/datasets/paulccg/which-gguf/viewer/kv_choices_mixed/test) or [filter the 510 changes in the browser](https://paul-cch.github.io/which-gguf/data/#example=keys). The 17,738 rows repeat the same questions on 14 builds. Run this query from the repository root with DuckDB.

```sql
SELECT q4k_q8v_vs_q8k_q4v AS change, count(*) AS questions
FROM 'data/kv_choices_mixed.parquet'
WHERE file_id = 'mixed-qwen4'
GROUP BY 1
ORDER BY 1;
```

Expect 40 gained, 59 lost and 1,168 unchanged. The table leaves correctness blank when the report cannot identify the chosen word. Use [the complete totals](../../docs/kv-choices/summary.csv) to measure accuracy. The report stores row numbers and scores. The original words remain in the [WinoGrande validation split](https://huggingface.co/datasets/ikawrakow/winogrande-eval-for-llama.cpp/blob/93f7fb0697ca6cd2c7e5727dcba3b7200fa4014c/winogrande-debiased-eval.csv).

## Try your own model

Download the [KV Choices Linux kit](https://github.com/paul-cch/which-gguf/releases/tag/kv-choices-v1.1.0), verify the checksums and [check the runtime requirements](kv-choices.md#try-48-questions). Run these commands from the parent of the extracted folder.

```bash
model='/path/to/a/trusted/model.gguf'
./kv-choices/kv-choices "$model" --download --mixed --out quick-mixed.json
```

This downloads a 155,325-byte CSV and checks the first 48 questions. Use `--csv wino.csv` in place of `--download` for offline use. The full run uses 1,267 questions and can take hours. Use four threads for the larger models. For a split model, point `model` to the first part and keep both files together.

```bash
./kv-choices/kv-choices "$model" --csv wino.csv --mixed --full --threads 2 --out mixed.json
```

Read a pair as **keys first, values second**. In the last row, the first column uses Q4 keys and Q8 values. “Gained” counts questions this setting got right that Q8 keys and Q4 values missed. “Lost” counts the opposite changes. The rows above it use F16 as the reference. The printed MiB figures sum the KV buffers reported by llama.cpp for the main batches, each rounded to two decimal places. They exclude the model, recurrent state and other allocations. For a hybrid model, the KV numbers describe only part of its context memory.

## Study design

The earlier [perplexity comparison](mixed.md) found large differences between these two settings on Qwen2.5 0.5B and Qwen3 0.6B. The [uniform-cache study](choices-viewer.md) used the same type for keys and values. This follow-up tests whether **more questions go from wrong to right than right to wrong when switching from Q4 keys to Q8 keys** and lowering values from Q8 to Q4. It is an exploratory follow-up. We chose the comparison after seeing the earlier results. The 48-question setup run on SmolLM2 135M also preceded the full mixed study. It uses a different batch and stays separate.

1. Use both Q4_K_M and Q3_K_M weights for [all six small models](choices-models.json) from the earlier study, including models with little difference in perplexity. Compare cache formats within a single file. Give each file its own F16 reference. We chose the two larger models after seeing some of the small-model results. We show them separately.
2. Use the same [WinoGrande validation split](https://huggingface.co/datasets/allenai/winogrande/viewer/winogrande_xl/validation), prompt pairs, aligned ending and [decision rule](wino.md). Score both continuations. The more likely ending wins. Break exact ties in favor of the first word and report them.
3. Keep the official llama.cpp b13638 Haswell CPU libraries, two threads, Flash Attention, 128 batch tokens, 128 microbatch tokens and up to eight 256-position sequences. The [small patch](wino-mixed.patch) lets the scorer pass different key and value types. Check that the library reports both requested types on every pass.
4. Split rows by zero-based index modulo six. Test all six orders of F16, Q8/Q4 and Q4/Q8 across the six groups. Repeat the first 24 questions with F16, one sentence at a time. Exclude that control from the main comparison. Check whether F16 counts, including each group, agree with the earlier run. Equal counts alone cannot prove identical per-question choices.
5. For each file, report right answers, gains, losses and ties for both mixed caches against F16 and against one another. Keep the sizes and signs of the changes visible. The same questions recur across files. Pooling them as independent observations would exaggerate the evidence.

The task measures short English sentences, often only a few words of continuation. Both answer options can be plausible. Many small models score near chance, and training overlap is possible. Use your own workload to check coding, chat, images or long documents.

[Runner and source build](kv-choices.md#build-from-source) · [Scoring implementation](wino_score.cpp) · [Input and result checks](kv_choices.py)
