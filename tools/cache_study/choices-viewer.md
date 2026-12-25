# Which answers changed?

**Qwen4 got 17 fewer questions right, but changed 111 answers.** We held the GGUF fixed and switched both keys and values from F16 to Q4_0. Of 1,267 WinoGrande questions, 64 went from right to wrong and 47 went the other way.

[Explore the changes](https://paul-cch.github.io/which-gguf/kv-choices/) · [Get the offline reader](https://github.com/paul-cch/which-gguf/releases/tag/kv-choices-viewer-v1.0.0) · [Test a local model](kv-choices.md) · [Download the table](../../docs/kv-choices/summary.csv)

| Model | Weights | F16 right | Q8 right | Q4 right | Q4 lost | Q4 gained | Q4 changed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4 35B A3B | UD-IQ2_XXS | 910 | 898 | 893 | 64 | 47 | 111 |
| SmolLM2 135M | Q4_K_M | 675 | 662 | 641 | 136 | 102 | 238 |
| SmolLM2 135M | Q3_K_M | 638 | 650 | 656 | 112 | 130 | 242 |
| Gemma 3 270M | Q3_K_M | 669 | 668 | 676 | 167 | 174 | 341 |
| Qwen3.5 0.8B | Q3_K_M | 735 | 727 | 731 | 84 | 80 | 164 |

Every row uses all 1,267 questions. The last three columns compare Q4 with F16. Q8 and Q4 refer to Q8_0 and Q4_0 in the KV cache. The weights column names the file quantization. We used the [same CPU scorer](wino_score.cpp) in llama.cpp b13638 for all five runs. The [Qwen4 study](wino.md) uses four threads and a separate driver. The [smaller models](choices-models.json) use two threads. These were the first four smaller files to finish in the set of twelve. We also include a 48-question setup check, which uses a different batch.

## Two results worth inspecting

1. **The score can hide hundreds of changes.** Gemma 3 270M gained seven correct answers overall. [341 of its choices changed](https://paul-cch.github.io/which-gguf/kv-choices/#model=gemma-270-q3&cache=q4). The small models scored close to chance on a two-option task. These results give little reason to prefer a particular format for everyday use.
2. **Similar counts can cover different questions.** The two SmolLM2 files changed 238 and 242 choices. Just 79 rows changed in both runs. Of those, 53 moved in the same direction and [26 moved in opposite directions](https://paul-cch.github.io/which-gguf/kv-choices/#model=smol-135-q4&cache=q4&with=smol-135-q3&show=opposite&row=34). Each file has its own F16 baseline.

Batching matters too. We ran the first 24 questions with F16 again, one sentence at a time. Qwen4 changed two choices, [gaining one](https://paul-cch.github.io/which-gguf/kv-choices/#model=qwen4&cache=q4&row=5) and [losing one](https://paul-cch.github.io/which-gguf/kv-choices/#model=qwen4&cache=q4&row=6). Both also changed in the Q4 comparison. The four small runs had no changes in this short control. The comparison cannot isolate cache rounding from every effect of the runtime. See the [batching study](batching.md).

This is a short English reading task. The result depends on the model, weights, prompt, scorer and CPU kernels. It does not measure long chats, coding, generation speed, GPU kernels or floating-point 4-bit formats. The questions are public and could have appeared in training.

## Read your own test

1. Run [KV Choices](kv-choices.md) with `--out my-results.json`. Open the JSON with **Open my results**. Choose **Open a second report** to compare runs on the same questions. A quick check compares only with another quick check.
2. To see the words, choose **Open local CSV** and select the original `wino.csv`. The online version can also fetch the public 155,325-byte [CSV prepared by ikawrakow](https://huggingface.co/datasets/ikawrakow/winogrande-eval-for-llama.cpp/blob/93f7fb0697ca6cd2c7e5727dcba3b7200fa4014c/winogrande-debiased-eval.csv). The reader checks the file size and SHA-256 before parsing. The report itself contains no questions.
3. Filter by gains, losses or row number. Rows start at zero. **Save row results as CSV** writes all rows for the selected run. The file records correct (1), wrong (0) or unknown (blank), ties, the direction of each change and the F16 control where available.

When a choice changes, the two-option task lets us reconstruct which cache was right. A change in the F16 control also reveals the original F16 result. For other rows where all three agree, the report omits the chosen word. The viewer leaves those results unknown. Counts for both right and both wrong are still available in aggregate.

The viewer checks that the counts, row lists, six groups and three comparisons agree. It cannot authenticate a report. A custom build appears as a different scorer. Files stay in memory in this tab, and sharing is disabled while a local result is selected.

## Offline use and reproduction

Download `kv-choices.html` and `SHA256SUMS` from the same [release](https://github.com/paul-cch/which-gguf/releases/tag/kv-choices-viewer-v1.0.0). Run `sha256sum --ignore-missing -c SHA256SUMS` in that folder and check that the HTML passed. Open the HTML directly in a modern browser. It includes the examples, styles, fonts and reader. Its content security policy blocks network fetches. External links still open their destinations if you choose them.

The [Qwen4 report](../../data/winogrande-cache.json) keeps the original driver format. The build script copies its paired results unchanged and checks the counts against its 19 passes. The [other reports](../../data/kv-choices/) use KV Choices 1.0 JSON. To verify the example files and build a fresh offline copy from this checkout, run these commands from the repository root.

```sh
python3 tools/cache_study/choices_page.py --offline kv-choices.html
node --test tests/kv-choices.test.js
```

Set `WINOGRANDE_CSV` to your local CSV path to exercise the full question parser in the tests. Use `--write` to regenerate `samples.js` and `summary.csv` from the checked reports.

WinoGrande is by Sakaguchi, Le Bras, Bhagavatula and Choi. See [the paper](https://arxiv.org/abs/1907.10641) and the [original validation data](https://huggingface.co/datasets/allenai/winogrande/tree/01e74176c63542e6b0bcb004dcdea22d94fb67b5/winogrande_debiased).
