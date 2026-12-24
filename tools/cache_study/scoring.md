# Why did a 135M model use 1.2 GiB to score 8K tokens?

On SmolLM2-135M, a change to how llama.cpp handles token scores cut median peak memory from **1,222 MiB to 467 MiB** at 8,192 tokens. The model, cache and text stayed the same. Both builds reported 22.3733 perplexity.

[Compare the process peaks](https://paul-cch.github.io/which-gguf/context-length/#measured-scoring) · [Download all 45 readings](../../data/scoring-memory.csv) · [Plan a different model](https://paul-cch.github.io/which-gguf/context-length/)

## Where the memory goes

The [b13638 evaluator](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/tools/perplexity/perplexity.cpp#L503-L612) asks the model for a score for every vocabulary entry at each position in the second half of a chunk. With more than one batch it copies those rows into a vector and scores them together at the end. SmolLM2’s vocabulary has 49,152 entries. At 8,192 tokens the copy holds 4,096 × 49,152 × 4 bytes, or **768 MiB**. The vector reserves space for twice that much. A virtual reservation only needs physical pages as the program touches them.

[animeshpthk’s change in llama.cpp PR #34900](https://github.com/ggml-org/llama.cpp/pull/34900) scores each batch as it arrives. We tested the [evaluator source at ef35ec7](https://github.com/ggml-org/llama.cpp/blob/ef35ec7d8e1d345a0e12b6d273c05fc4806d25bb/tools/perplexity/perplexity.cpp#L556-L656) with the same b13638 headers and shared libraries as the rebuilt original. Only `perplexity.cpp` changed between these two builds.

The [context calculator](contexts.md) uses the original scoring path for its estimates. Chat has a different memory cost. A single chat output needs one vocabulary row, and it has no second-half copy.

## What we measured

Peak resident memory in MiB. Each cell gives the median and the range of three runs. The last column gives the perplexity printed by all three programs on all three runs for that row.

| Model | Tokens | Official b13638 | Rebuilt b13638 | Streaming | PPL |
|---|---:|---:|---:|---:|---:|
| SmolLM2-135M | 2,048 | 523.9 (523.9–525.7) | 525.0 (523.7–525.3) | 332.8 (331.9–333.1) | 13.5533 |
| SmolLM2-135M | 4,096 | 761.7 (754.6–763.2) | 762.6 (759.6–762.7) | 377.4 (377.3–378.8) | 17.0982 |
| SmolLM2-135M | 6,400 | 1,014.7 (1,013.6–1,030.0) | 1,014.3 (978.6–1,029.1) | 428.3 (413.3–428.6) | 22.1454 |
| SmolLM2-135M | 8,192 | 1,222.3 (1,220.8–1,234.1) | 1,222.2 (1,220.2–1,234.9) | 467.0 (465.3–467.6) | 22.3733 |
| Qwen3-0.6B | 2,048 | 1,672.7 (1,647.8–1,815.6) | 1,724.8 (1,680.6–1,827.7) | 1,263.6 (1,261.4–1,263.7) | 16.1296 |

The rebuilt original and the streaming variant used the same compiler and flags. Compare those two columns to isolate the evaluator change. The official executable provides a separate check on the shipping version. The streaming build used less peak memory in every paired run. Its median dropped by 61.8% on SmolLM2 at 8,192 tokens and 26.7% on Qwen3 at 2,048 tokens.

The 8K SmolLM2 drop was 755.2 MiB. That’s close to the 768 MiB copy. On Qwen3 the two original builds showed more run-to-run variation, and the difference between medians was smaller than the calculated copy. A process peak includes model mappings, allocations outside the evaluator and pages that the OS keeps resident. Subtracting the two peaks cannot tell you exactly how many pages one allocation used.

## Scope of the test

We ran [SmolLM2-135M-Instruct](https://huggingface.co/unsloth/SmolLM2-135M-Instruct-GGUF/tree/9e6855bc4be717fca1ef21360a1db4b29d5c559a) and [Qwen3-0.6B](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/tree/50968a4468ef4233ed78cd7c3de230dd1d61a56b) in Q4_K_M on a Linux x86-64 CPU. Each run used a fresh process, the Haswell backend, two threads, Flash Attention, 512 batch tokens, 128 microbatch tokens, F16 keys and values, repacking enabled, one sequence and no GPU. GNU time recorded the maximum resident set size in KiB.

Each case scored one chunk from the start of the WikiText-2 raw test split with the default stride and no saved logits. The first half provides context. At 8,192 tokens the second half supplies 4,095 next-token predictions. Shorter windows score different positions. Compare scores within a row only.

After seeing the first round, including a large difference between the two stock programs on Qwen3, we repeated the five cases twice. Each program ran all five cases before the next program started. We rotated the order so every program ran first, second and third once. Other CPU work ran on the same VM. This experiment measured memory. It did not measure speed.

The printed scores agree to four decimal places. That leaves open small numerical differences. This test covers two models and one passage on one computer. It does not cover GPU offload, saved logits, multiple sequences, answer quality or longer corpora.

## Check the published numbers

From the repository root with Python 3.12, run the summary against the [CSV](../../data/scoring-memory.csv) and [browser chart](../../docs/context-length/scoring.js). It checks the input and program identity across repetitions, run order, copied and reserved byte counts, displayed scores and chart values. It reads no model files.

```sh
python3 -m pip install -r tools/requirements.txt
python3 tools/cache_study/score_summary.py
```

## Reproduce the comparison

Use Linux with AVX2, GNU time, `prlimit` and a C++17 compiler. We used GCC 11.4. Set `LLAMA_SRC` to a clean checkout of [cbe12fc](https://github.com/ggml-org/llama.cpp/tree/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4) and `LLAMA_BIN` to the directory containing `llama-perplexity` and its shared libraries in the [b13638 Ubuntu x64 CPU release](https://github.com/ggml-org/llama.cpp/releases/tag/b13638). The [runtime manifest](large_inputs.json) lists the required file hashes.

```sh
mkdir score-study
curl --fail --location --output score-study/proposal.cpp \
  https://raw.githubusercontent.com/ggml-org/llama.cpp/ef35ec7d8e1d345a0e12b6d273c05fc4806d25bb/tools/perplexity/perplexity.cpp
bash tools/cache_study/build-score-pair.sh "$LLAMA_SRC" "$LLAMA_BIN" \
  score-study/proposal.cpp score-study/build
python3 tools/cache_study/score_memory.py --download
for n in 1 2 3
do
  python3 tools/cache_study/score_memory.py --runtime "$LLAMA_BIN" \
    --build score-study/build --out "score-study/round-$n" --round "$n" || exit 1
  python3 tools/cache_study/score_memory.py --runtime "$LLAMA_BIN" \
    --build score-study/build --out "score-study/round-$n" --round "$n" --check || exit 1
done
python3 tools/cache_study/score_summary.py --rounds \
  score-study/round-1 score-study/round-2 score-study/round-3
```

The build script checks both source files before compiling. The download step fetches only the two required GGUFs and the test text. Use a fresh output directory for each round. The runner records hashes of all three executables and every log. The summary checks the three runs against each other. Your peaks can differ from ours.
