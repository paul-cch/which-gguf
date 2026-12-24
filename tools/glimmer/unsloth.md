# Do the Q8 and Q4 vision files change Muse Glimmer’s answers?

A [question on Unsloth’s Glimmer page](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/discussions/5) asks whether Q8 is lossless. The weights change when you quantize them. This comparison asks how often a change reaches the answer a person sees.

## Plan fixed before running Q8 or Q4

We already know the [BF16 results](README.md#chartqa-results) on this sample. We will reuse those saved responses, including the two that reached the output limit. This follow-up compares the three [Unsloth vision files from one revision](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/tree/3fd47b689ebdc2e160b537717cae869a85e1811a). The earlier Meta INT4 condition used a different file. Its scores cannot substitute for Q4_K_M.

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
