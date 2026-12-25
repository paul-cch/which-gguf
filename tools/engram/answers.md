# Why did the smallest Qwen4 file use more RAM?

Replacing Unsloth’s IQ4_NL lookup table with Qmint’s Q1_0 saved **8.05 GiB on disk**. With automatic loading, the smaller pair used **214 MiB more RAM at peak** on our Linux CPU. Keeping those same files and adding `--lazy-mode on` brought the peak down by **572 MiB**. All 1,267 scores stayed the same when we changed the loading mode.

[Compare any two setups](https://paul-cch.github.io/which-gguf/qwen4-ple/answers/) · [Use the offline version](https://github.com/paul-cch/which-gguf/releases/download/qwen4-ple-answers-v1.0.0/qwen4-ple-answers.html) · [Plan for your hardware](ple.md)

## Try on-demand loading

Keep [Unsloth’s first shard](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf) and use [Qmint’s Q1_0 table](https://huggingface.co/qmint-ai/Qwen4-35B-A3B-GGUF/blob/31042fdb397e7edf2b49b8b0c43090049da62250/ple-shards/Qwen4-35B-A3B-PLE-1bit-Q1_0.gguf_file) as the second file. These two files total 13.74 GiB. Keep the numbered name of the first file. Point `--ple` at the second file wherever you keep it. Leave memory mapping enabled.

Here’s a one-turn CPU chat example for llama.cpp b13638. Replace `on` with `auto` to compare the two modes on your own prompt. The benchmark below uses a separate scorer.

```sh
FIRST=UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
TABLE=ple-shards/Qwen4-35B-A3B-PLE-1bit-Q1_0.gguf_file
llama-cli -m "$FIRST" --ple "$TABLE" --offline --lazy-mode on \
  --no-repack --fit off -ngl 0 -b 128 -ub 128 -ctk f16 -ctv f16 \
  -c 2048 -t 4 -tb 4 -fa on --single-turn -n 128 -p 'Why does ice float?'
```

With memory mapping, [automatic loading in b13638](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/src/llama-model-loader.cpp#L1192-L1217) reads this tensor on demand only if it exceeds 4 GiB. The 10.73 GiB IQ4_NL table qualifies. The 2.68 GiB Q1_0 table falls below the threshold.

After loading, all of Q1_0 was resident in the process. None of IQ4_NL was. After scoring, the process had 2.28 to 2.48 GiB of IQ4_NL resident. A different set of prompts can touch different rows, and Linux can reclaim file pages. We didn’t measure cold start, time to first token or GPU memory here.

## How many answers changed?

We held the 11.88 GB UD-IQ2_XXS first file fixed, used F16 keys and values and changed only the per-layer embedding table (PLE) and its loading mode. The comparison below counts changes from IQ4_NL. A gain means the new setup got a question right that IQ4_NL missed. A loss means the reverse.

| Table | Loading | Both files | Peak RSS | Correct / 1,267 | Gained | Lost |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Unsloth IQ4_NL | auto | 21.79 GiB | 14.32 GiB | 905 | — | — |
| Qmint Q2_0-opt | auto | 16.43 GiB | 14.78 GiB | 901 | 59 | 63 |
| Which GGUF PTQ1_0 | auto | 15.23 GiB | 14.51 GiB | 910 | 66 | 61 |
| Qmint Q1_0 | auto | 13.74 GiB | 14.53 GiB | 916 | 74 | 63 |
| Qmint Q1_0 | on | 13.74 GiB | 13.97 GiB | 916 | 74 | 63 |

With automatic loading the four tables agreed on 1,033 questions. All four got 783 right and 250 wrong. They disagreed on 234. Q1_0 changed 137 answers relative to IQ4_NL, for a net gain of 11. Across the six groups the net changes ranged from six fewer correct to eight more. This single English sentence-completion task gives little reason to rank the tables for chat, code or long contexts.

Peak RSS is the highest resident memory of any one of the six scoring processes for each setup. The difference between two maxima can involve different groups. For Q1_0, switching to on-demand reads lowered the peak within **every** group, by 564, 580, 578, 584, 608 and 590 MiB in group order. A separate serial check of 24 questions saved 2.30 GiB. These numbers include the first file, table pages, caches, runtime and scoring buffers. Leave room for the rest of the system.

[1,267 rows](../../docs/qwen4-ple/answers/rows.csv) · [21 pairwise comparisons](../../docs/qwen4-ple/answers/pairs.csv) · [42 memory readings](../../docs/qwen4-ple/answers/memory.csv) · [File paths and hashes](ple-files.json)

## What we held fixed

We followed [the plan published before this comparison](https://github.com/paul-cch/which-gguf/blob/df4f60dadfe08dd762f93ae0d0857dab11c00f48/tools/engram/ple.md#how-we-will-compare-answers). We had already seen earlier PTQ1_0 results. The test is exploratory.

1. For each [WinoGrande](https://arxiv.org/abs/1907.10641) validation item, the scorer tried both options in the blank and picked the one that made the same sentence ending more likely. It used no chat template or answer labels. There were no ties. See the [scoring rule](../cache_study/wino.md).
2. We used llama.cpp b13638 on four Linux AVX2 CPU threads with Flash Attention, memory mapping and no repacking. We split the validation set by zero-based row number modulo six. Each group started a fresh process with up to eight sequences, 128 input tokens per batch and 256 positions per sequence. Each full pass decoded 53,111 tokens and scored 14,200.
3. The first 24 questions also ran one at a time. Compared with the batched answers, IQ4_NL changed 0, Q2_0-opt changed 1, PTQ1_0 changed 2 and Q1_0 changed 2. These checks stay outside the totals. See [how batching affects choices](../cache_study/batching.md).
4. We planned the forced-loading check for group 0 and the serial control. After seeing those results we repeated the other five groups. All seven Q1_0 score files matched their automatic counterparts byte for byte. We checked the loader’s lazy byte count, matched the mapped file by device and inode in `/proc/self/smaps` and read peak RSS with Linux `wait4`.
5. The viewer also shows [an earlier cache experiment](../../data/winogrande-cache.json). All seven PTQ1_0 F16 score files matched across the two studies. With PTQ1_0, Q8_0 got 898 right and Q4_0 got 893. Those two settings have peak RSS readings but no table-specific page counts. If you change both the table and cache, you can’t isolate either effect.

## Check the published data without weights

From the repository root, use Python 3.11+ and Node.js 20+. The default check verifies the pinned reports, scores, group sizes, digests and generated CSV files. Add `--parquet` with PyArrow installed to compare the [dataset](https://huggingface.co/datasets/paulccg/which-gguf/viewer/qwen4_ple_answers/test) row by row. Add `--write` to regenerate the tables and browser data from these reports.

```sh
python3 tools/engram/ple_answers.py --offline qwen4-ple-answers.html
python3 -m unittest discover -s tests -p test_ple_answers.py
node --test tests/qwen4-ple-answers.test.js
```

The offline file contains the comparisons, three CSV downloads and the code to read an optional local question file. The online page can fetch the [155 kB original CSV](https://huggingface.co/datasets/ikawrakow/winogrande-eval-for-llama.cpp/blob/93f7fb0697ca6cd2c7e5727dcba3b7200fa4014c/winogrande-debiased-eval.csv) when you choose **Load text**. Both versions verify its SHA-256 before displaying the sentences. The published rows contain correctness flags and row numbers. Q1_0 needs only one column because both loading modes matched.

## Repeat the experiment with weights

Follow [the Linux scorer instructions](ple.md#run-the-comparison-locally) through `--combine`. They cover all four tables, the six groups, the serial controls and both planned Q1_0 checks. Keep the score directories private. You only need the first shard and one table on disk at a time.

For the other five groups, set `FIRST` and `TABLE` to the Q1_0 pair above. Reuse the same scorer binary, the original question CSV and the absolute path to the b13638 runtime in `LLAMA_BIN`.

```sh
python3 tools/engram/ple_verdicts.py --csv "$CSV" \
  --private ./private-ple --out ./private-ple/verdicts.json
python3 tools/engram/ple_lazy.py --local --csv "$CSV" \
  --report ./private-ple/comparisons.json --out ./private-lazy \
  --binary "$PWD/ple-score" --runtime "$LLAMA_BIN" --first "$FIRST" --ple "$TABLE"
python3 tools/engram/ple_lazy.py --local --csv "$CSV" \
  --report ./private-ple/comparisons.json --out ./private-lazy --check
```

`--local` lets the checker accept your own original report. It still checks the inputs, scoring protocol and binary against that report. Compare your results with [the first 30 runs](../../data/qwen4-ple/comparisons.json), [the five follow-ups](../../data/qwen4-ple/lazy.json) and [the per-row verdicts](../../data/qwen4-ple/verdicts.json). Expect memory and timing to vary.
