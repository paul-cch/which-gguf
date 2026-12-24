# Did Q8 vision change Muse Glimmer’s chart answers?

**Yes. Switching the vision file from BF16 to Q8_0 changed 6 of 100 answers.** The Q8 file saved 1.80 GB on disk and 1.68 GiB of peak server RAM. Two correct answers became wrong. Four answers changed without affecting the exact score.

[Inspect the six changes](https://paul-cch.github.io/which-gguf/muse-glimmer/?a=q8&b=bf16#answers) · [See Q4_K_M against BF16](https://paul-cch.github.io/which-gguf/muse-glimmer/?a=q4&b=bf16#answers) · [Download the calculator and data](https://github.com/paul-cch/which-gguf/releases/tag/glimmer-v1.2)

[![Compared with BF16, Q8 changed six answers and lost two exact matches. Q4 changed ten answers and gained two exact matches while losing two.](../../media/glimmer-answers.png)](https://paul-cch.github.io/which-gguf/muse-glimmer/?a=q8&b=bf16#answers)

Each square represents one question. The two grids use the same order. We used the three [Unsloth vision files](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/tree/3fd47b689ebdc2e160b537717cae869a85e1811a), Magnitude’s IQ3_XXS text GGUF and a 256-token image cap in llama.cpp b13638 on a Linux CPU.

| Vision file | Download | Peak server RAM | Exact / 100 | Relaxed / 100 | Same answer as BF16 | At 64-token limit |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 3.85 GB | 14.55 GiB | 54 | 61 | 100 | 2 |
| Q8_0 | 2.06 GB | 12.87 GiB | 52 | 59 | 94 | 1 |
| Q4_K_M | 1.66 GB | 12.53 GiB | 54 | 59 | 90 | 1 |

We calculated savings from the unrounded byte counts. Peak RAM includes the text model and all server buffers. The three files gave nonempty replies on all 100 questions.

## Where the scores changed

We ran this comparison to answer [a question about Q8 vision](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/discussions/5). Before running Q8 or Q4, we [chose Q8 agreement with BF16 as the primary result](https://github.com/paul-cch/which-gguf/blob/20cf0bbf2002f55a523a5094c5e4a5de3fdc82dd/tools/glimmer/unsloth.md). We compared the entire answer after trimming whitespace and ignoring case. The texts stay on the test machine.

1. **Q8_0 vs BF16.** Q8 lost two exact matches on human questions [997](https://huggingface.co/datasets/HuggingFaceM4/ChartQA/viewer/default/test?row=997) and [1210](https://huggingface.co/datasets/HuggingFaceM4/ChartQA/viewer/default/test?row=1210). Both losses remained under the 5% numeric tolerance. Neither reply hit the length limit on either question. Across the 98 questions where both replies stayed below the limit, five answers changed.
2. **Q4_K_M vs BF16.** Q4 gained two exact matches and lost two. Both gains were already correct within the numeric tolerance under BF16. The two losses were still wrong with tolerance. Eight of the 98 pairs below the length limit differed.
3. **Q4_K_M vs Q8_0.** [Seven answers differed](https://paul-cch.github.io/which-gguf/muse-glimmer/?a=q4&b=q8#answers). Q4 gained three exact matches and lost one. Both scored 59 with tolerance, each getting one question right that the other missed.
4. **Q4_K_M vs Meta INT4.** These files differ in size by only 64 bytes. They have different SHA-256 digests, the same planned vision memory and [two different answers](https://paul-cch.github.io/which-gguf/muse-glimmer/?a=q4&b=int4#answers). Neither change affected the scores. This comparison with Meta is exploratory.

Of the two smaller Unsloth files, Q8 reproduced BF16’s answers more often on this sample. Q4 saved a further 391 MB and matched BF16’s exact total, with different mistakes. These 100 questions on 99 charts cannot tell us which file is more accurate on other images or text models. We tested short answers, one CPU build and one image budget. We kept every length-limited reply in the main counts.

## Method

We reused the [BF16 responses](README.md#chartqa-results) from the earlier study, including the two that reached the output limit. This follow-up compares the three [Unsloth vision files from one revision](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/tree/3fd47b689ebdc2e160b537717cae869a85e1811a). The earlier Meta INT4 condition used a different file. Its scores cannot substitute for Q4_K_M.

1. Keep the same 50 human and 50 machine questions, in the same order, on 99 charts. Use the same [IQ3_XXS text GGUF](https://huggingface.co/magnitudedev/Muse-Glimmer-1.5-30B-GGUF/tree/a0b873f58bfa56735dbf948ca50f84178e1c7754/IQ3_XXS), CPU build b13638, four threads and [original request code](answers.py). Use the 256-token image cap, 4,096-token context, greedy decoding, seed 44 and 64-token output limit. Keep all completions.
2. Run Q8_0 and then Q4_K_M. For each question, require identical prompt token counts, image hashes and dataset indices across all three files. Compare the full normalized answers after trimming outer whitespace and converting to lowercase. The primary result is the number of Q8_0 answers that differ from BF16. Also compare Q4_K_M with BF16 and Q8_0.
3. Count exact and relaxed matches to the single reference label for each image and question. Use the [original rule](../vision/chartqa.md) for a 5% tolerance on nonzero numeric targets. Report paired gains and losses against BF16, empty replies, length limits, whole-server peak resident memory and file sizes. A different answer can still receive the same score.
4. Independently recompute the scores from private responses and the published labels. Publish row numbers, flags, counts and hashes. Keep responses, questions and images out of the results.

These are fixed examples from one chart-reading dataset with one quantized text model. The same scores could hide different answers, and matching answers here would say little about dense screenshots, photographs, video or another text quantization.

## Reproduce

Use the [Linux environment and sample](README.md#reproduce-the-conversion) for the original study. Put `chartqa.parquet`, the IQ3_XXS model and the three Unsloth projectors in one directory. The combined model files need about 19 GB. The script checks their SHA-256 values before inference. Use a new private results directory.

```sh
python3 tools/glimmer/unsloth.py --server /path/to/llama-server \
    --files /path/to/inputs --private ./glimmer-answers
```

If you ran the original four variants with the pinned code, add `--baseline /path/to/earlier/private` to reuse BF16. The script audits all 400 old checkpoints before reuse and saves new checkpoints separately. Use the same arguments with `--check` to verify the report without running a model.

## Check the scores without downloading weights

From the repository root, run these commands with Python 3.12 and [PyArrow](../requirements.txt). They read the published tables, check the question IDs and recompute the gains, losses and agreement counts.

```sh
python3 tools/glimmer/summary.py
python3 tools/glimmer/contrasts.py
node --test tests/glimmer.test.js
```

The [row table](../../data/glimmer-chartqa.csv) has one entry for each question and file. Join on `row`, since two questions use the same chart. Each `matches_*` column compares the entire normalized answer with the named file. A `True` flag can mean both files gave the same wrong answer.

The [comparison table](../../data/glimmer-pairs.csv) has 90 rows. For each of 15 pairs it reports exact and relaxed scores for the full sample, the 50 human questions and the 50 machine questions. Read each row as a switch from `reference` to `file`. The number of changed answers equals `gained + lost + changed_same_score`. The numbers in `changed_at_limit` and `changed_below_limit` split that same total by whether either reply reached 64 tokens.

## Rerun Q8 and Q4 after the four-file study

Finish the [first run and its score check](README.md#verify-the-scores). Keep the same shell and the same private checkpoint directory. These two extra files take 3,719,591,904 bytes on disk. Check for existing copies and leave room for the private checkpoints and logs. The download commands skip files that already exist and verify both digests before inference. If a transfer stops partway through, move the incomplete file aside before trying again.

```sh
(
  set -eu
  umask 077
  set -C
  cd "$g"
  repo="https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/3fd47b689ebdc2e160b537717cae869a85e1811a"
  for format in Q8_0 Q4_K_M; do
    file="mmproj-Muse-Glimmer-1.5-30B-$format.gguf"
    if [ ! -e "$file" ] && [ ! -L "$file" ]; then
      curl -fL "$repo/$file" > "$file"
    fi
  done
  sha256sum --check <<'DIGESTS'
c4710bf65bd1434e801932207a8912944b0b00153c748949fd76b266f7e5eb48  mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf
117d56155de6e58119cc05d29ec1a7a9870c27430ec519648c3323bd3179a629  mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf
DIGESTS
)
```

Once both checks pass, run the two new files. The first command reuses all 100 BF16 answers from the original study. The second checks the saved scores against the ChartQA reference labels without running the model again. The last compares each pair of answer strings on your machine and writes scores and agreement flags to a new file.

```sh
(
  set -eu
  umask 077
  set -- --files "$g" --server "$LLAMA_LIB_DIR/llama-server" \
    --baseline "$g/private" --private "$g/unsloth-private"
  python3 tools/glimmer/unsloth.py "$@"
  python3 tools/glimmer/unsloth.py "$@" --check
  python3 tools/glimmer/paired.py --baseline "$g/private" \
    --followup "$g/unsloth-private" --out "$g/combined.csv"
)
```

Keep both private directories on the test machine. They contain model replies. The public table excludes replies, reference labels, questions and images. Our row timings and whole-server memory readings are specific to the machine and run.
