# Which answers changed?

**Q8 changed fewer answers than Q4 on all 14 builds.** We held each GGUF fixed and compared Q8_0 and Q4_0 with F16. On Qwen3 0.6B with Q4_K_M weights, Q8 got one more answer right than F16. It changed 153 choices. Q4 got 56 fewer right and changed 546.

[Explore the changes](https://paul-cch.github.io/which-gguf/kv-choices/) · [Get the offline reader](https://github.com/paul-cch/which-gguf/releases/tag/kv-choices-viewer-v1.2.0) · [Test a local model](kv-choices.md) · [Download the table](../../docs/kv-choices/summary.csv)

| Model | Weights | F16 right | Q8 right | Q4 right | Q8 changed | Q4 changed | Q4 lost | Q4 gained |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Qwen4 35B A3B](https://paul-cch.github.io/which-gguf/kv-choices/#model=qwen4&cache=q4) | UD-IQ2_XXS | 910 | 898 | 893 | 100 | 111 | 64 | 47 |
| [Muse Glimmer 1.5 30B](https://paul-cch.github.io/which-gguf/kv-choices/#model=glimmer&cache=q4) | IQ3_XXS | 1006 | 1004 | 983 | 38 | 91 | 57 | 34 |
| [SmolLM2 135M](https://paul-cch.github.io/which-gguf/kv-choices/#model=smol-135-q4&cache=q4) | Q4_K_M | 675 | 662 | 641 | 129 | 238 | 136 | 102 |
| [SmolLM2 135M](https://paul-cch.github.io/which-gguf/kv-choices/#model=smol-135-q3&cache=q4) | Q3_K_M | 638 | 650 | 656 | 110 | 242 | 112 | 130 |
| [Gemma 3 270M](https://paul-cch.github.io/which-gguf/kv-choices/#model=gemma-270-q4&cache=q4) | Q4_K_M | 664 | 670 | 658 | 124 | 362 | 184 | 178 |
| [Gemma 3 270M](https://paul-cch.github.io/which-gguf/kv-choices/#model=gemma-270-q3&cache=q4) | Q3_K_M | 669 | 668 | 676 | 141 | 341 | 167 | 174 |
| [Qwen2.5 0.5B](https://paul-cch.github.io/which-gguf/kv-choices/#model=qwen25-05-q4&cache=q4) | Q4_K_M | 686 | 684 | 652 | 152 | 516 | 275 | 241 |
| [Qwen2.5 0.5B](https://paul-cch.github.io/which-gguf/kv-choices/#model=qwen25-05-q3&cache=q4) | Q3_K_M | 713 | 715 | 631 | 158 | 514 | 298 | 216 |
| [Qwen3 0.6B](https://paul-cch.github.io/which-gguf/kv-choices/#model=qwen3-06-q4&cache=q4) | Q4_K_M | 689 | 690 | 633 | 153 | 546 | 301 | 245 |
| [Qwen3 0.6B](https://paul-cch.github.io/which-gguf/kv-choices/#model=qwen3-06-q3&cache=q4) | Q3_K_M | 698 | 681 | 677 | 157 | 487 | 254 | 233 |
| [Qwen3.5 0.8B](https://paul-cch.github.io/which-gguf/kv-choices/#model=qwen35-08-q4&cache=q4) | Q4_K_M | 719 | 725 | 728 | 96 | 153 | 72 | 81 |
| [Qwen3.5 0.8B](https://paul-cch.github.io/which-gguf/kv-choices/#model=qwen35-08-q3&cache=q4) | Q3_K_M | 735 | 727 | 731 | 94 | 164 | 84 | 80 |
| [Gemma 3 1B](https://paul-cch.github.io/which-gguf/kv-choices/#model=gemma-1-q4&cache=q4) | Q4_K_M | 751 | 762 | 732 | 63 | 163 | 91 | 72 |
| [Gemma 3 1B](https://paul-cch.github.io/which-gguf/kv-choices/#model=gemma-1-q3&cache=q4) | Q3_K_M | 737 | 739 | 726 | 60 | 171 | 91 | 80 |

Every row uses all 1,267 questions. Read the last four columns against F16. Q8 and Q4 refer to both keys and values. The weights column names the file quantization. We used the [same CPU scorer](wino_score.cpp) in llama.cpp b13638 for all 14 runs. The [Qwen4 study](wino.md) uses a separate driver. It and [Muse Glimmer](large_inputs.json) use four threads. We [resumed both Glimmer tests](choices-mixed.md#controls-and-restarts) after their initial time limits. The [twelve smaller files](choices-models.json) use two threads. The two 48-question setup checks use different batches and stay out of this table.

**[Compare Q8 keys with Q8 values](choices-mixed.md)** on the same weights. Choose **Mix Q8 and Q4** to see gains, losses and the size of the KV buffers for each build.

Open **Compare full runs** in the [viewer](https://paul-cch.github.io/which-gguf/kv-choices/) to sort by the number of changes, net score change or model family. Select a file to see its map. With one published full run selected, **Save map as PNG** exports all 1,267 results, including the row-by-row changes. It leaves out question text and local reports. Use the model menu to compare a second file on the same questions.

## Two results worth inspecting

1. **The score can hide hundreds of changes.** Gemma 3 270M gained seven correct answers overall. [341 of its choices changed](https://paul-cch.github.io/which-gguf/kv-choices/#model=gemma-270-q3&cache=q4). The small models scored close to chance on a two-option task. These results give little reason to prefer a particular format for everyday use.
2. **Similar counts can cover different questions.** The two SmolLM2 files changed 238 and 242 choices. Just 79 rows changed in both runs. Of those, 53 moved in the same direction and [26 moved in opposite directions](https://paul-cch.github.io/which-gguf/kv-choices/#model=smol-135-q4&cache=q4&with=smol-135-q3&show=opposite&row=34). Each file has its own F16 baseline.

Batching matters too. We ran the first 24 questions with F16 again, one sentence at a time. Qwen4 changed two choices, [gaining one](https://paul-cch.github.io/which-gguf/kv-choices/#model=qwen4&cache=q4&row=5) and [losing one](https://paul-cch.github.io/which-gguf/kv-choices/#model=qwen4&cache=q4&row=6). Both also changed in the Q4 comparison. Glimmer and the twelve small runs had no changes in this short control. The comparison cannot isolate cache rounding from every effect of the runtime. See the [batching study](batching.md).

This is a short English reading task. The result depends on the model, weights, prompt, scorer and CPU kernels. It does not measure long chats, coding, generation speed, GPU kernels or floating-point 4-bit formats. The questions are public and could have appeared in training.

## Read your own test

1. Run [KV Choices](kv-choices.md) with `--out my-results.json`. Open the JSON with **Open my results**. Choose **Open a second report** to compare runs on the same questions. Use `--mixed` to [put the extra memory into keys or values](choices-mixed.md). K8 V4 means Q8 keys and Q4 values. A second report must cover the same cache formats and number of questions.
2. To see the words, choose **Open local CSV** and select the original `wino.csv`. The online version can also fetch the public 155,325-byte [CSV prepared by ikawrakow](https://huggingface.co/datasets/ikawrakow/winogrande-eval-for-llama.cpp/blob/93f7fb0697ca6cd2c7e5727dcba3b7200fa4014c/winogrande-debiased-eval.csv). The reader checks the file size and SHA-256 before parsing. The report itself contains no questions.
3. Filter by gains, losses or row number. Rows start at zero. **Save row results as CSV** writes all rows for the selected run. The file records correct (1), wrong (0) or unknown (blank), ties, the direction of each change and the F16 control where available.

When a choice changes, the two-option task lets us reconstruct which cache was right. A change in the F16 control also reveals the original F16 result. For other rows where all three agree, the report omits the chosen word. The viewer leaves those results unknown. Counts for both right and both wrong are still available in aggregate.

The viewer checks that the counts, row lists, six groups and three comparisons agree. It cannot authenticate a report. A custom build appears as a different scorer. Files stay in memory in this tab, and sharing is disabled while a local result is selected.

## Work with individual questions

The [mixed table](https://huggingface.co/datasets/paulccg/which-gguf/viewer/kv_choices_mixed/test) has 17,738 rows across all 14 builds. See [the column names and an example query](choices-mixed.md#look-up-one-build).

The [uniform table](https://huggingface.co/datasets/paulccg/which-gguf/viewer/kv_choices/test) has 15,204 rows for the twelve smaller files. The same 1,267 questions recur across files. Compare one file at a time. From the repository root, try this example with PyArrow.

```python
from collections import Counter

import pyarrow.parquet as pq

rows = pq.read_table("data/kv_choices.parquet", filters=[("file_id", "=", "qwen3-06-q4")])
print(Counter(rows["q4_vs_f16"].to_pylist()))
```

You should see 721 unchanged, 301 lost and 245 gained. The three correctness columns are null when all three caches agree. Averaging the available labels would give a misleading score because it excludes every unanimous decision. Use [summary.csv](../../docs/kv-choices/summary.csv) for overall scores. Use `row_id` to join the original validation split and `group_id` to check the six run orders.

## Offline use and reproduction

Download `kv-choices.html` and `SHA256SUMS` from the same [release](https://github.com/paul-cch/which-gguf/releases/tag/kv-choices-viewer-v1.2.0). Run `sha256sum --ignore-missing -c SHA256SUMS` in that folder and check that the HTML passed. Open the HTML directly in a modern browser. It includes the examples, styles, fonts and reader. Its content security policy blocks network fetches. External links still open their destinations if you choose them.

The [Qwen4 report](../../data/winogrande-cache.json) keeps the original driver format. The build script copies its paired results unchanged and checks the counts against its 19 passes. The [other reports](../../data/kv-choices/) use KV Choices JSON. The mixed setup check uses the 1.1 scorer. To verify the example files and build a fresh offline copy from this checkout, run these commands from the repository root.

```sh
python3 tools/cache_study/choices_page.py --offline kv-choices.html
node --test tests/kv-choices.test.js
python3 tools/cache_study/choices_rows.py
```

The last command checks both Parquet tables and needs PyArrow. Add `--write` to rebuild them. Set `WINOGRANDE_CSV` to your local CSV path to exercise the full question parser in the tests. Use `choices_page.py --write` to regenerate `samples.js` and `summary.csv` from the checked reports.

WinoGrande is by Sakaguchi, Le Bras, Bhagavatula and Choi. See [the paper](https://arxiv.org/abs/1907.10641) and the [original validation data](https://huggingface.co/datasets/allenai/winogrande/tree/01e74176c63542e6b0bcb004dcdea22d94fb67b5/winogrande_debiased).
