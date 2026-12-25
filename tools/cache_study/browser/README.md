# KV Cache Lab

[Try the lab](https://huggingface.co/spaces/paulccg/kv-cache-lab) · [Open the goalkeeper example](https://paul-cch.github.io/which-gguf/kv-lab/#n=30&w=q4) · [Scores for all 64 pairs](../../../docs/kv-lab/scores.csv) · [Model files](https://huggingface.co/unsloth/SmolLM2-135M-Instruct-GGUF/tree/9e6855bc4be717fca1ef21360a1db4b29d5c559a)

Try “The goalkeeper watched the **ball** rise into the air.” Now replace **ball** with **crowd**. Which sentence makes the last four words and the period more likely?

| KV cache | Browser pick | Share of the two likelihoods | Context at 256 positions |
| --- | --- | ---: | ---: |
| F16 | ball | 58.8% | 5.63 MiB |
| Q8_0 | ball | 54.9% | 3.93 MiB |
| Q4_0 | crowd | 71.5% | 2.52 MiB |

All three used the same SmolLM2 135M Instruct Q4_K_M weights. We scored the shared ending, including the space before “rise”. Each percentage is the likelihood after the favored prefix divided by the sum of the two likelihoods. Even a very unlikely ending can have a large share. The percentages do not measure correctness.

## How often did the choice change?

We wrote [64 sentence pairs](sentences.tsv) for this demonstration, with no answer key. Some make either choice plausible. We ran every pair in the browser and on a Linux CPU, using two weight files and three cache formats. We picked the four shortcuts after inspecting results. The rows below compare caches **within each build and weight file**.

| Weights | Runtime | Q8_0 vs F16 | Q4_0 vs F16 |
| --- | --- | ---: | ---: |
| Q4_K_M | Chromium, WebAssembly | 4 / 64 | 8 / 64 |
| Q4_K_M | Linux AVX2 | 4 / 64 | 10 / 64 |
| Q3_K_M | Chromium, WebAssembly | 1 / 64 | 7 / 64 |
| Q3_K_M | Linux AVX2 | 4 / 64 | 10 / 64 |

Holding the cache at F16, changing from the browser to the Linux build changed six choices with Q4_K_M weights and five with Q3_K_M. The two builds use different CPU kernels. We checked the four shortcuts in Chromium, Firefox and WebKit on Linux with Q4_K_M weights. Their browser scores matched exactly. Other browsers and processors may give different scores.

For an accuracy test with labels and a larger model see [Qwen4 on 1,267 WinoGrande questions](../batching.md). To run that test yourself, see [KV Choices](../kv-choices.md).

## What the scorer does

The [browser patch](browser.patch) adapts the [Linux scorer](../wino_score.cpp) to the WebAssembly runtime. It loads a verified model once, creates a fresh context for each cache, and emits every target token and its loss. Both builds use llama.cpp b13638, one CPU thread, one sequence of 256 positions, Flash Attention, 128-token batches, the default cache rotation and no weight repacking. Each complete sentence can have up to 129 tokens. There is no need to process the final token to score it.

1. Form a prefix from the opening, one space and one choice. Add a space and the ending. Use the model’s normal start token where applicable. Skip chat formatting and special token parsing.
2. Check that the prefix has the same tokens before and after adding the ending. Both choices must leave exactly the same ending tokens. Clear memory between sentences.
3. For each ending token, compute the negative log probability from the preceding logits using a double-precision log-sum-exp. Sum the losses. The lower sum wins. A tie stays a tie. The browser groups tokens that split a UTF-8 character for display.
4. Calculate the share for A as `1 / (1 + exp(loss_A − loss_B))`. The signed difference `loss_B − loss_A` is positive for A. The token table shows which choice each difference favors and its magnitude in nats.

The memory reading sums the `context` entries from `llama_get_memory_breakdown`. It includes the KV cache and any rotation buffers. It excludes the weights, graph workspace, file buffers and browser. The browser validates the model’s size and SHA-256 before letting llama.cpp read it. Its worker uses the same verified bytes throughout. Terminating the worker releases the model. The lab records neither new prompts nor their scores.

## Reproduce the results

Use a trusted checkout. Start at the repository root with Python 3.11 or later. These first two checks need no weights. The second uses Node 20 or later.

```sh
python3 -IB tools/cache_study/browser/reproduce.py
node --test tests/kv-lab.test.js
```

To rescore examples, choose one of the two pinned GGUFs you already have or download it from the model link above. The [manifest](../choices-models.json) lists both exact hashes. Set `MODEL` to its local path.

For the browser run, install Playwright for Python and a compatible browser. The script intercepts resource requests and supplies the checked-in assets from disk. No HTTP server is needed. Use `--browser firefox` or `--browser webkit` to try the other engines.

```sh
python3 -IB tools/cache_study/browser/reproduce.py --model "$MODEL" --browser chromium --limit 4
```

For the Linux run, [verify and extract the KV Choices 1.0 kit](../kv-choices.md#try-48-questions) first. Use x86-64 Linux with AVX2, FMA, F16C, BMI2, glibc 2.34 or later, GLIBCXX_3.4.30 and GNU OpenMP.

```sh
python3 -IB tools/cache_study/browser/reproduce.py --model "$MODEL" --native ./kv-choices --limit 4
```

Omit `--limit 4` for the full set. The script prints disagreement counts against the corresponding saved runtime and the largest loss difference. Add `--strict` to fail on a changed pick or an absolute loss difference of at least 0.0000001. [Saved browser token losses and native totals](../../../docs/kv-lab/examples.js) · [CSV with one row per sentence pair, weight file and cache](../../../docs/kv-lab/scores.csv).

## Rebuild the worker

With [Emscripten 7.0.5](https://emscripten.org/docs/getting_started/downloads.html), GNU patch, CMake and Ninja on Linux, use a clean llama.cpp checkout at [cbe12fc](https://github.com/ggml-org/llama.cpp/tree/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4). Set `LLAMA_SRC` to that directory. The script writes the engine and license files to `docs/kv-lab`. Use an empty build folder.

```sh
bash tools/cache_study/browser/build.sh "$LLAMA_SRC" ./build-kv-lab
```

This is a CPU-only wasm32 build with SIMD and WebAssembly exceptions. Three upstream constants exceed 32-bit sizes in the MoE, lazy loading and quantization code. The lab runs a small dense model with lazy loading disabled and never quantizes weights. If the Wasm digest or size changes, inspect the build before updating the integrity check in [worker.js](../../../docs/kv-lab/worker.js). Verify the saved scores again.
