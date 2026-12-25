# Neutrino-2 on CPU with packed weights

[Check RAM](https://paul-cch.github.io/which-gguf/neutrino-cpu/) · [GGUF](https://huggingface.co/paulccg/Neutrino-2-Trellis) · [Run the checks](../../../tools/neutrino/packed/) · [Stock llama.cpp results](../)

This independent conversion of [Neutrino-2 by Fermion Research](https://huggingface.co/FermionResearch/Neutrino-2) needs a custom Linux build. The file is 5,230,688,960 bytes. Read the [license](../LICENSE.md), [notice](../NOTICE), [Apache terms](../LICENSE-APACHE-2.0.txt) and [list of changes](CHANGES.txt).

Powered by Neutrino, Fermion Research

## What did the Vulkan check find?

The [Linux Vulkan kit](../../../tools/neutrino/vulkan/) estimates memory and tests the packed operations before you download Neutrino-2. I used Mesa lavapipe on a CPU. There was no physical GPU. [All settings and test results](vulkan-checks.json) refer to this build.

1. With the distributed library, [252 synthetic cases passed and 140 were unsupported](vulkan-cases.csv). The raw test process returned success. The launcher reports an incomplete result for this driver. A separate [software integer dot product experiment](../../../tools/neutrino/vulkan/software.md) ran all 392 comparisons and passed. That library stays out of the download.
2. [The planner table](vulkan-plans.csv) compares the full GGUF with a [77,380-byte compressed sizing template](trellis-shape.xz). The 63 CPU plans and 22 completed software Vulkan plans all matched. In the separate experiment, another 22 completed plans matched. The template retains tensor shapes and offsets, replaces token strings with numbered placeholders and omits the model weights.
3. At 8K with F16 cache and all layers requested, the regular build planned 114 MiB of weights on Vulkan0 and 4,862 MiB on the host. With software dot products enabled, the planner moved 4,381 MiB to Vulkan0 and left 595 MiB on the host. Neither placement measures hardware VRAM or speed.
4. At 128K, the driver rejected F16, Q8_0 and Q8_0 keys with Q4_0 values when the cache was on the device. Both builds accepted Q4_0 there, and F16 with the cache on CPU. Those rejections apply to this setup.

The CSV labels the regular Vulkan build `release` and the separate software experiment `qa`. `cpu` uses the downloadable build with `--device none`. Each accepted configuration has one row per buffer. Rejected configurations have no allocation figures. `cpu_kv=1` requests `--no-kv-offload`. In the other rows llama.cpp decides placement. Cache types list keys first.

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

## Does the Trellis file accept pictures?

Yes, with the original Inkling 2 Mini Q8_0 projector and this CPU build. We checked 16 drawings and four no-image prompts. [See the pictures and replies](https://paul-cch.github.io/which-gguf/neutrino-cpu/vision/), [read the JSON](../vision.json) or [repeat the check](../../../tools/neutrino/vision/).

## How fast was the packed model?

[Explore each pair and each decode step](https://paul-cch.github.io/which-gguf/neutrino-cpu/#speed) · [Download the times](timing/steps.csv) · [Check the result](timing/summary.json)

I used four threads on an eight-vCPU Linux VM reporting an Intel Core i5-13500T. Both builds read the same 5.23 GB Trellis file. Both require AVX2. Only `libggml-cpu.so.1` differed between the two runtime folders.

Each timed run warmed up on addition, cleared the context, then answered the same question about the Moon. The first prediction used 52 prompt tokens. The next 31 predictions each used one token. The timer covered model evaluation through the return of the score vector. It excluded loading, token selection, hashing and output. I used one 2,048-token slot, F16 keys and values, Flash Attention, 512 batch tokens and 128 microbatch tokens.

I ran four pairs, putting each build first twice. The ratios divide the median elapsed time for the reference build by the median for the patched build.

| Work | Reference | Patched | Ratio |
|---|---:|---:|---:|
| Process 52 prompt tokens | 50.46 s | 6.04 s | 8.36× |
| Decode 31 tokens | 177.02 s | 13.83 s | 12.80× |

The decode rates were **0.18 and 2.24 tokens/s** respectively. Patched decode times ranged from 13.46 to 14.34 seconds. The reference took 176.43 to 178.44 seconds. Peak child RSS reached 5,511 MiB across the ten processes. The values come from one short timed prompt on a VM. I didn’t measure Q5_0, other processors or long-context throughput.

For correctness I ran eight different prompts on both builds first. All 62 next-token choices matched, as did their 200,058-element float32 score vectors by SHA-256. The four timing pairs repeated 35 of those steps each. That brings the total to 202 paired steps and **40,411,716 scores** including repeats. Matching the reference preserves its mistakes too.

The [ten reports](timing/) contain the prediction IDs and digests needed to repeat the comparison offline. In `steps.csv` each row times one prediction on one build. `pair` identifies the trial and `order` tells you which build ran first. `cpu_seconds` adds process CPU time across threads. `peak_child_rss_kib` applies to the whole process and repeats on each row. From the project root, run

```sh
python3 -IB tools/neutrino/packed/compare.py data/neutrino-2/packed/timing check
python3 -IB tools/neutrino/packed/timing.py
```

## Synthetic CPU measurements

[Trellis timings](trellis.csv) and [normal-float timings](nf.csv) give thread CPU seconds. There are three repetitions per setting. The two tests covered 20,480 and 98,304 distinct synthetic rows respectively. Each timed repetition processed 32,768 and 262,144 rows respectively, including repeats. I varied the method order. See [check.cpp](../../../tools/neutrino/packed/check.cpp) and [check-nf.cpp](../../../tools/neutrino/packed/check-nf.cpp).

Dividing median scalar time by median AVX2 time gave 10.01–11.97× for decoding a Trellis tile and taking its dot product, and 6.56–10.83× for the normal-float operation. These timings isolate two operations. I excluded throughput from the earlier two-thread model check because that machine was paging. The four-thread measurements above came from a separate run.

Run `python3 -IB tools/neutrino/packed/verify.py` from the repository root to check the published files without downloading a model. Add `--gguf` and a local path to check the entire 5.23 GB file.
