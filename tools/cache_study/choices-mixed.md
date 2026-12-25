# Should the extra bits go to keys or values?

When Q8 keys and Q8 values both fit, there’s little reason to choose between them on a memory budget. If only one side fits at Q8, the two commands below can use the same amount of cache space and give different answers.

| In llama.cpp | Key type | Value type |
| --- | --- | --- |
| `-ctk q8_0 -ctv q4_0` | Q8_0 | Q4_0 |
| `-ctk q4_0 -ctv q8_0` | Q4_0 | Q8_0 |

Check [the memory plan](https://paul-cch.github.io/which-gguf/kv-cache/#budget) first. Some models use different widths for keys and values. Equal cache size also leaves room for differences in compute memory.

## Try your own model

Download the [KV Choices Linux kit](https://github.com/paul-cch/which-gguf/releases/tag/kv-choices-v1.1.0), verify the checksums and [check the runtime requirements](kv-choices.md#try-48-questions). Run these commands from the parent of the extracted folder.

```bash
model='/path/to/a/trusted/model.gguf'
./kv-choices/kv-choices "$model" --download --mixed --out quick-mixed.json
```

This downloads a 155,325-byte CSV and checks the first 48 questions. Use `--csv wino.csv` in place of `--download` for offline use. The full run uses 1,267 questions and can take hours.

```bash
./kv-choices/kv-choices "$model" --csv wino.csv --mixed --full --threads 2 --out mixed.json
```

Read a pair as **keys first, values second**. In the last row, the first column uses Q4 keys and Q8 values. “Gained” counts questions this setting got right that Q8 keys and Q4 values missed. “Lost” counts the opposite changes. The first three rows compare each setting with F16. The printed MiB figures sum the KV buffers reported by llama.cpp for the main batches, each rounded to two decimal places. They exclude the model, recurrent state and other allocations. For a hybrid model, the KV numbers describe only part of its context memory.

## Study design

The earlier [perplexity comparison](mixed.md) found large differences between these two settings on Qwen2.5 0.5B and Qwen3 0.6B. The [first WinoGrande study](choices-viewer.md) used the same type for keys and values. This follow-up tests whether **more questions go from wrong to right than right to wrong when switching from Q4 keys to Q8 keys** and lowering values from Q8 to Q4. It is an exploratory follow-up. We chose the comparison after seeing the earlier results. The 48-question setup run on SmolLM2 135M also preceded the full mixed study. It uses a different batch and stays separate.

1. Use both Q4_K_M and Q3_K_M weights for [all six small models](choices-models.json) from the earlier study, including models with little difference in perplexity. Compare cache formats within a single file. Give each file its own F16 reference. Keep any larger-model extension separate.
2. Use the same [WinoGrande validation split](https://huggingface.co/datasets/allenai/winogrande/viewer/winogrande_xl/validation), prompt pairs, aligned ending and [decision rule](wino.md). Score both continuations. The more likely ending wins. Break exact ties in favor of the first word and report them.
3. Keep the official llama.cpp b13638 Haswell CPU libraries, two threads, Flash Attention, 128 batch tokens, 128 microbatch tokens and up to eight 256-position sequences. The [small patch](wino-mixed.patch) lets the scorer pass different key and value types. Check that the library reports both requested types on every pass.
4. Split rows by zero-based index modulo six. Test all six orders of F16, Q8/Q4 and Q4/Q8 across the six groups. Repeat the first 24 questions with F16, one sentence at a time. Exclude that control from the main comparison. Check whether F16 counts, including each group, agree with the earlier run. Equal counts alone cannot prove identical per-question choices.
5. For each file, report right answers, gains, losses and ties for both mixed caches against F16 and against one another. Keep the sizes and signs of the changes visible. The same questions recur across files. Pooling them as independent observations would exaggerate the evidence.

The task measures short English sentences, often only a few words of continuation. Both answer options can be plausible. Many small models score near chance, and training overlap is possible. Use your own workload to check coding, chat, images or long documents.

[Runner and source build](kv-choices.md#build-from-source) · [Scoring implementation](wino_score.cpp) · [Input and result checks](kv_choices.py)
