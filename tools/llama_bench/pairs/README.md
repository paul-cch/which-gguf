# Compare two llama-bench runs

[Open 1,661 comparisons](https://paul-cch.github.io/which-gguf/llama-bench/results/) · [Get the offline viewer](https://github.com/paul-cch/which-gguf/releases/download/llama-bench-pairs-v1.0.0/llama-bench-pairs.html) · [Download the tables](https://huggingface.co/datasets/paulccg/llama-bench-pairs)

One RTX 5090 ran Qwen4-35B-A3B UD-Q4_K_M at 197.37 tokens/s. Asking the CPU to handle experts from the first 12 layers cut that to 106.57 tokens/s. Both tests used 4,096 cached tokens. [Khadim Hussain’s two measurements](https://paul-cch.github.io/which-gguf/llama-bench/results/#k199.k200) also show a 5,428 MiB difference in peak GPU use across the settings. That includes other work on the GPU.

On an 80-core M5 Ultra, switching the KV cache from F16 to Q8_0 at 128K changed generation speed by **−20.6% to +18.1%** across eight models. Five ran slower and three ran faster. [Compare all 48 pairs](https://paul-cch.github.io/which-gguf/llama-bench/results/#matrix) from tristanbes, including six starting depths per model. The same models recur in the rows. A small difference may be noise.

## Test your own hardware

1. Choose hardware, a model, a setting to change, and two runs. Select **Try it locally**. The two commands use [llama-bench b13638](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/tools/llama-bench/README.md) with one generation test and three repetitions each.
2. Replace the filename after `-m` with the path to your own GGUF. For a split model start with the first part and keep every part together. Check your available memory before testing long contexts. Use the same binary, hardware, threads and other settings on both sides. The commands leave file loading and threads at your local defaults. They omit the cache flags if the source didn’t report them.
3. Save standard output to a different new JSON file for each command. Open or drop each report on the corresponding button. You can compare the same setting change on a different file. The viewer warns if the names differ. A filename does not establish that the weights are identical.

The viewer checks the requested setting, every other shared configuration field, and all three sample times against the mean and sample SD. It rejects extra changes, mixed tests, embeddings, automatic memory fitting and tensor buffer overrides. File comparisons require two different filenames and sizes with the same reported parameter count. Flags alone cannot verify actual device placement.

Processing stays in the browser. The share link, Markdown and CSV contain only the selected public results. To compare more than two reports, try the [general reader](https://paul-cch.github.io/which-gguf/llama-bench/).

## Rebuild the data

Run from the root of [this release](https://github.com/paul-cch/which-gguf/tree/llama-bench-pairs-v1.0.0) with Python 3.11 or later. These commands create an isolated environment, fetch the 111 pinned public source files into a new directory, verify their SHA-256 digests and compare all three Parquet tables and the browser data with the published versions. No weights are needed.

```sh
python3 -m venv .venv-pairs
.venv-pairs/bin/python3 -m pip install huggingface_hub==2.8.0 pyarrow==27.0.0
.venv-pairs/bin/python3 -IB tools/llama_bench/pairs/build.py inputs --fetch --csv tables
.venv-pairs/bin/python3 -IB tools/llama_bench/pairs/offline.py llama-bench-pairs.html
python3 -IB tests/test_llama_bench_pairs.py
node --test tests/llama-bench-pairs.test.js
```

Omit `--fetch` to reuse the verified inputs. Omit `--csv tables` for a read-only check. Only `--write` replaces the three Parquet tables and `docs/llama-bench/results/data.js`. The final JavaScript test uses Node.js 22 or later. The offline viewer embeds the measurements, source links, licenses, fonts and scripts. Its content security policy blocks connections and pins the exact script and style contents.

## Which rows match?

The [pair table](https://github.com/paul-cch/which-gguf/releases/download/llama-bench-pairs-v1.0.0/pairs.csv) has one row per unordered pair. Join `a_id` and `b_id` to `run_id` in [measurements](https://github.com/paul-cch/which-gguf/releases/download/llama-bench-pairs-v1.0.0/measurements.csv). The [sources](https://github.com/paul-cch/which-gguf/releases/download/llama-bench-pairs-v1.0.0/sources.csv) table gives the pinned revision for each source. A pair always comes from one dataset. The dataset card [defines the columns](https://huggingface.co/datasets/paulccg/llama-bench-pairs#use-the-tables).

- We require the same recorded date, hardware, CPU, host RAM, driver, backend, build, threads, batch, microbatch, Flash Attention, file loading mode, model, reported parameter count, repository, revision, generation length and repeat count. Missing settings can conceal real differences.
- We change one of five fields at a time. There are 972 pairs for context depth, 413 for model file, 172 for CPU expert layers, 52 for requested GPU layers and 52 for KV type. The filename must be identical unless the model file changes. We excluded 54 possible Qwen3.8 file comparisons with different reported parameter counts. Matching the count still cannot isolate bit width from quantization method or other weight differences.
- The 947 measurements cover 628 groups with at least two settings, plus four measurements with no match. A measurement can appear in more than one group. We checked the index a second way by testing every possible pair for one changed setting.
- Rates cover generation alone. For 114 Apple silicon records we divided the token count by the measured time for each repetition and checked the reported arithmetic mean and sample SD. We used the original six-decimal generation summaries after this check. For the other 833 records we used the authors’ published summaries. Nine of the 947 measurements have a generation SD above 10% of the mean. Every affected comparison is flagged.
- The context depth is the number of tokens already cached at the start of the timed generation. A 512-token duration estimate extrapolates from 128 or 256 new tokens. It omits prompt processing and sampling. The model can slow as the cache fills.
- Khadim Hussain recorded some peak GPU memory readings with `nvidia-smi` every 0.4 seconds. The peak covers the whole setting and includes desktop use. Different depths can share a peak, so the viewer only compares it when depth stays fixed.

## Selection and credit

| Original measurements | Author | Rows used |
| --- | --- | ---: |
| [llama-bench results on consumer GPUs and laptops](https://huggingface.co/datasets/khadim-hussain/llama-bench-consumer-gpus/tree/2d8973a712df9f9f06fdddeb2041dde94e581c8a) | [Khadim Hussain](https://khadim.tech/llm-benchmarks) | 199 |
| [Measured llama.cpp benchmarks](https://huggingface.co/datasets/LocalLLMAdvisor/local-llm-advisor-benchmarks/tree/5344bd2819acb1fccb43814895a54f14c4e61955) | [Local LLM Advisor](https://localllmadvisor.com) | 634 |
| [M5 Ultra LLM speed](https://huggingface.co/datasets/tristanbes/m5-ultra-llm-bench/tree/cb78e33292442f8f6f430dd3a3b9acdef4fe9707) | [tristanbes](https://huggingface.co/tristanbes) | 96 |
| [Nanbeige4.3-3B on a 64GB M5 Pro Mac mini](https://huggingface.co/datasets/pratikgx/nanbeige4.3-3b-m5-pro-mac-mini-bench/tree/cebbfa6c45aa09930e679f21203bee96cf243bac) | [Pratik Gandhi](https://huggingface.co/pratikgx) | 6 |
| [LFM3-1.7B on Apple M5 Pro Mac mini](https://huggingface.co/datasets/pratikgx/lfm3-1.7b-m5-pro-mac-mini-bench/tree/c3bcfcac1a98ff507f1a666d3681c528cb4ec4c7) | [Pratik Gandhi](https://huggingface.co/pratikgx) | 4 |
| [Qwen3.8-27B pi-adapted on a 64GB M5 Pro Mac mini](https://huggingface.co/datasets/pratikgx/qwen3.8-27b-pi-adapted-m5-pro-mac-mini-bench/tree/fa107f039ff3ed62bbcc06e2db1ec5cdeab23f9f) | [Pratik Gandhi](https://huggingface.co/pratikgx) | 8 |

We kept 199 of Khadim Hussain’s 219 records, excluding eight Ollama rows and 12 shorter trials. We kept 634 of 645 Local LLM Advisor records from the two first-party files, excluding the 11 Strata comparisons. For 117 of the retained records, the notes include a CPU expert count even though `-ngl` was 99. We read that count, host details and SD from the notes. When the original filename shows a UD quantization, we retain that prefix.

For tristanbes we used the 96 llama.cpp results from the long-context tests, checked against pass B. We left out MLX runs. For Pratik Gandhi we used the raw llama-bench generation records for Nanbeige4.3 3B, LFM3-1.7B, Qwen3.8 27B and its Pi merge. The Pi merge remains separate from the base. We use means throughout, including when a source card discusses medians.

These measurements and comparisons are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Which GGUF? selected and matched the records, normalized names and units, extracted settings from notes, and recalculated applicable timing summaries. Keep the relevant authors, source links and license, and describe any further changes. No authorship of the original measurements or endorsement by the authors is implied. Code is [MIT](https://github.com/paul-cch/which-gguf/blob/llama-bench-pairs-v1.0.0/LICENSE).
