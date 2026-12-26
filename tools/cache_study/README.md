# Cache compression or smaller weights?

**[Test your own GGUF on 48 questions](kv-choices.md)** with F16, Q8 and Q4. The Linux kit runs on CPU and reports which questions changed. Use the full 1,267 questions to compare scores.

**[Same endings at 2K and 16K](https://paul-cch.github.io/which-gguf/kv-precision/)** Glimmer’s Q4 cache used 238.06 MiB in our scorer and changed 192 of 4,092 next-token predictions at 16K. The default CLI uses a smaller sliding-window buffer and needs 87.24 MiB for the same context. [Why the numbers differ](matched.md#where-the-context-memory-goes) · [Q4 and Q8 results](uniform.md)

**[Should you put Q8 in the keys or the values?](https://paul-cch.github.io/which-gguf/kv-choices/#model=mixed-qwen4&cache=pair)** Moving Q8 from keys to values cost Qwen4 19 correct answers on 1,267 short sentences. Muse Glimmer gained eight. [See the memory cost, controls and all 14 builds](choices-mixed.md).

**[Which answers changed?](https://paul-cch.github.io/which-gguf/kv-choices/)** Across 14 builds, switching from F16 to Q8 cache changed 38 to 158 answers per build. Q4 changed 91 to 546. [Find your model or download the results](choices-viewer.md).

[The memory comparison](https://paul-cch.github.io/which-gguf/cache-vs-weights/) shows how much memory a change saves. This experiment asks a second question. How close do the resulting next-token predictions stay to a Q4_K_M model with an F16 cache?

**[Q8 keys or Q8 values?](mixed.md)** The follow-up tests all nine combinations of F16, Q8 and Q4 at 2K context. On Qwen2.5 0.5B Instruct, compressing only the keys to Q4 raised perplexity from 12.32 to 112.62. Compressing only the values gave 12.38. [Compare your settings](https://paul-cch.github.io/which-gguf/kv-cache/) or [run the check locally](local.md).

**[How small can the KV cache go?](controls.md)** With a 2% perplexity cutoff, Q8 keys and Q4 values saved 59.4% of KV memory on two small Qwens. SmolLM2 reached the same cutoff with Q5 keys. [Change the cutoff](https://paul-cch.github.io/which-gguf/kv-cache/#precision) or compare the 33 follow-up measurements, including six rotation controls per file.

**[What changes at 30B and 35B?](large.md)** Swapping Q8 keys and Q4 values changed perplexity by less than 0.1% on Muse Glimmer and compact Qwen4. Both used 2,048 tokens of context and four WikiText-2 passages. [Compare the 18 runs](https://paul-cch.github.io/which-gguf/kv-cache/#large).

## Results

**Q8_0 cache stayed closest to the reference in all 48 model-window comparisons.** This uses the lowest mean forward KL divergence, our [original primary measure](https://github.com/paul-cch/which-gguf/blob/db7fb6da79539b8f22899c71781c6bae5a409a23/tools/cache_study/README.md). Q4_0 cache freed more memory. On two of the six models, it changed the most likely token more than half the time.

![Top choices changed at 3.0% to 6.0% of positions with Q8 cache and 6.5% to 63.9% with Q4 cache](../../docs/cache-vs-weights/predictions.png)

Perplexity here is relative to the same GGUF with an F16 cache. The ranges use the eight individual passages. The overall ratio uses all 7,168 predictions per setting. The last column changes the weights and keeps the cache at F16.

| Model | Q8 cache | Q4 cache | Q4 range | Q3 weights |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5 0.5B Instruct | 1.016 | 11.302 | 6.082–23.231 | 1.010 |
| Qwen3 0.6B | 1.000 | 5.224 | 2.386–6.772 | 1.120 |
| Gemma 3 270M IT | 0.995 | 1.079 | 1.031–1.164 | 0.980 |
| SmolLM2 135M Instruct | 1.000 | 1.037 | 1.005–1.060 | 1.108 |
| Gemma 3 1B IT | 1.003 | 1.030 | 1.010–1.050 | 1.028 |
| Qwen3.5 0.8B | 1.001 | 1.012 | 0.995–1.028 | 1.033 |

The reference already uses quantized weights. Staying close to it and predicting the text well can give different rankings. For Qwen2.5 0.5B, Q8 cache saved 44.25 MiB. If you need to save 50 MiB, the Q3 file saved 56.61 MiB and gave a perplexity ratio of 1.010. The Q4 cache saved 68.25 MiB but gave a ratio of 11.302. [Try this comparison](https://paul-cch.github.io/which-gguf/cache-vs-weights/?test=Qwen2.5-0.5B-Instruct&free=50&prefix=all#quality-panel).

For the [follow-up](mixed.md) we chose the stock b13638 perplexity tool, shorter contexts and separate K and V formats. The original 8K test used the native CPU build in [tools/build-planner.sh](../build-planner.sh). The tests can share text from WikiText-2.

## Design

Use every repository in the [23 December snapshot](https://huggingface.co/datasets/paulccg/which-gguf/tree/v1.3.0) with Q3_K_M and Q4_K_M files that both have at most one billion tensor entries and at least 8,192 declared context tokens. These six pairs fit the available CPU and memory budget. Treat each publisher’s files as a pair within the same revision. Quantization procedures can differ between files.

| Model | GGUF publisher |
|---|---|
| SmolLM2 135M Instruct | [Unsloth](https://huggingface.co/unsloth/SmolLM2-135M-Instruct-GGUF) |
| Gemma 3 270M IT | [Unsloth](https://huggingface.co/unsloth/gemma-3-270m-it-GGUF) |
| Qwen3 0.6B | [Unsloth](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF) |
| Qwen2.5 0.5B Instruct | [Qwen](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) |
| Qwen3.5 0.8B | [Unsloth](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF) |
| Gemma 3 1B IT | [Unsloth](https://huggingface.co/unsloth/gemma-3-1b-it-GGUF) |

Each model has four conditions. Change K and V together when changing cache type.

| Condition | Weights | KV cache |
|---|---|---|
| Reference | Q4_K_M | F16 |
| Eight-bit cache | Q4_K_M | Q8_0 |
| Four-bit cache | Q4_K_M | Q4_0 |
| Smaller weights | Q3_K_M | F16 |

Run the pinned Linux x86-64 CPU build of [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098). Use 8,192 context tokens, batch size 512, microbatch 128, two threads, Flash Attention on, one sequence, and the default sliding-window allocation. Check loaded model, context and compute allocations against the existing plans before accepting a result. The host also uses memory for logits, file mappings and other allocations. The memory comparison uses only the three planned buffer sizes.

## Sampling and scoring

Take the raw WikiText-2 test split from the [archive used by llama.cpp](https://huggingface.co/datasets/ggml-org/ci/tree/927b3642933080f1b0e811e2f916e14c292992f9). Tokenize the complete split as plain text with no added or parsed special tokens. Divide the token stream into eight equal sections using integer division of `section_index × token_count` by eight. From the start of each section take an independent 8,192-token window. Use the model’s beginning-of-sequence token as the first entry when required, leaving room for 8,191 text tokens. Never carry cache state across windows.

Feed the actual preceding tokens to the model. Score the next token after prefixes of length 1,024, 1,032, …, 8,184. The 896 positions per window give 7,168 scored predictions per condition and model. All four settings use identical token IDs within a pair. The script verifies this directly. Different tokenizers can assign different passages and vocabulary sizes to different models.

1. **Primary measure** is mean forward KL divergence in nats, `Σ p log(p/q)` over the full vocabulary, where `p` is the reference distribution and `q` is the alternative. Smaller means closer to the reference.
2. **Top-choice change rate** is the fraction of scored positions where the most likely token differs from the reference. A changed prediction can be an improvement or a mistake.
3. **Next-token loss** is the mean negative natural log probability assigned to the actual next token. Compare with the reference on the same positions. Exponentiating the change in mean loss gives the ratio of perplexities on this sample. Also record the number of cases in which the most likely token matched the text.

Use the sum of each measure divided by the number of scored positions, including when pooling prefix bands. Keep windows as the unit for paired comparisons. Show results per model, including cases where one setting saves less memory. The reference already uses quantized weights. These measures cannot establish full-precision quality, chat quality, long-context retrieval, evaluation on unseen training data or performance on larger models.

## Reproduce

Use the [repository build instructions](../../README.md#reproduce) to install the data dependencies and build the pinned CPU library. The scoring program needs that library and the included catalog. The original GGUF header collection is optional here.

```sh
python3 -m pip install numpy==2.5.5
tools/cache_study/build.sh
python3 tools/cache_study/inputs.py --download
OPENBLAS_NUM_THREADS=1 python3 tools/cache_study/study.py
```

Read and follow each model’s terms before downloading. The inputs total about 4.6 GiB and the script checks their SHA-256 digests. The process also needs several GiB for temporary files. This is a multi-hour CPU job. Use a private local scratch directory. The default is `.work/cache-study`. Set `WORKDIR` before building to use a different parent directory.

The script first writes local token IDs and selected float32 logits. It converts the logits to log probabilities in float64, writes aggregate rows and removes the raw files after each comparison group. It saves results by a digest of the program, catalog and corpus. Run the same command after an interruption to resume. The default combined output is `.work/cache-study/cache-study.csv`.

## Verify an aggregate without running inference

```sh
python3 tools/cache_study/analyze.py
python3 -m unittest discover -s tests -p test_cache_quality.py
node --test tests/cache-quality.test.js
```

The [CSV](../../data/cache-study.csv) and [Parquet](../../data/cache_quality.parquet) tables cover six models × eight windows × four conditions × three prefix ranges. The [analysis](analyze.py) checks the expected file and input hashes, positions, pairings and memory plans. To export your own run in a clean checkout, use `python3 tools/cache_study/analyze.py --csv "$WORKDIR/cache-study/cache-study.csv" --write`. This replaces the checked-in tables and browser summary.

## Data credit

[WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext) was introduced by Stephen Merity, Caiming Xiong, James Bradbury and Richard Socher in [Pointer Sentinel Mixture Models](https://arxiv.org/abs/1609.07843). The text comes from Wikipedia contributors and carries its [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) and GFDL terms. The public results contain measurements and input hashes. Corpus text, token sequences, logits and model weights stay out of the release.
