# Neutrino-2 on CPU with packed weights

[Check RAM](https://paul-cch.github.io/which-gguf/neutrino-cpu/) · [GGUF](https://huggingface.co/paulccg/Neutrino-2-Trellis) · [Run the checks](../../../tools/neutrino/packed/) · [Stock llama.cpp results](../)

This independent conversion of [Neutrino-2 by Fermion Research](https://huggingface.co/FermionResearch/Neutrino-2) needs a custom Linux build. The file is 5,230,688,960 bytes. Read the [license](../LICENSE.md), [notice](../NOTICE), [Apache terms](../LICENSE-APACHE-2.0.txt) and [list of changes](CHANGES.txt).

Powered by Neutrino, Fermion Research

## What the smaller file changes

At an 8,192-token context with F16 keys and values the packed build planned **12,791 MiB less** than the stock Q5_0 build. The context itself occupied the same number of bytes at all 63 matched settings.

| CLI column, MiB | Trellis · custom build | Q5_0 · b13638 |
|---|---:|---:|
| Weights | 4,976 | 17,772 |
| Context | 459 | 459 |
| Compute | 203 | 197 |
| Total | 5,639 | 18,430 |

The planner rounds each column down independently. The [63 CLI plans](cpu-fit.csv) cover 2K through 128K, with separate F16, Q8_0 and Q4_0 choices for keys and values. The [C API plans](cpu-one-output.csv) provide bytes and request one output. Compute memory can differ between planners. Neither table measures peak resident RAM.

## Which checks passed?

1. [Chat requests](chat.json) used the model’s repository template, thinking off, greedy sampling, two threads and a 2K F16 context. All eight prompts and token sequences matched the [input references](../../../tools/neutrino/references.json). There were seven different questions. Streaming repeated the addition prompt.
2. Seven replies matched their expected strings. The copy prompt asked for `K7Q9`. The model declined to repeat it, hit the 12-token cap and failed the original stop-condition check. I kept that result. A separate 32-token run confirmed the refusal. The [stock Q5_0 test](../direct.json) returned all eight expected strings. One miss on this small set cannot establish a quality ranking.
3. [Full score vectors](paired.json) matched across the packed reference and AVX2 builds at all 15 comparable steps on addition and copying. The optimized copy run continued for another 20 tokens. The file records the next-token IDs and SHA-256 digest of each vector of 200,058 float32 scores.
4. The [conversion manifest](conversion.json) contains 1,051 tensor offsets, byte counts and digests. The converter compared the packed expert data with the original after reversing the layout, for 24 blocks × 128 experts × two matrices. Other changes include the Q8_0 embedding. See the [converter](../../../tools/neutrino/pack.py).

## Synthetic CPU measurements

[Trellis timings](trellis.csv) and [normal-float timings](nf.csv) give thread CPU seconds. There are three repetitions per setting. The two tests covered 20,480 and 98,304 distinct synthetic rows respectively. Each timed repetition processed 32,768 and 262,144 rows respectively, including repeats. I varied the method order. See [check.cpp](../../../tools/neutrino/packed/check.cpp) and [check-nf.cpp](../../../tools/neutrino/packed/check-nf.cpp).

Dividing median scalar time by median AVX2 time gave 10.01–11.97× for decoding a Trellis tile and taking its dot product, and 6.56–10.83× for the normal-float operation. These timings isolate two operations. The machine was paging in the full model test, so I excluded end-to-end throughput.

Run `python3 -IB tools/neutrino/packed/verify.py` from the repository root to check the published files without downloading a model. Add `--gguf` and a local path to check the entire 5.23 GB file.
