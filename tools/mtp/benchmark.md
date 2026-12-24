# Does MTP make this model faster on my CPU?

A prediction head adds memory and work. A draft can pay for that work when the main model accepts enough of its proposals. The balance depends on the CPU, model, prompt and runtime.

This is the protocol for the [Loyal 6GB experiment](../loyal/mtp/). It also includes a smaller test for your own GGUF. The script starts one local server at a time through a private Unix socket. It makes no downloads. Use trusted model files and a trusted llama-server binary.

## Loyal 6GB results

On this Linux CPU, the built-in two-token draft made little difference to the median decode rate. Five prompts ran faster and five ran slower. The model accepted 705 of 1,058 suggestions. For a first chat we’d use the smaller [6.16 GB file](https://huggingface.co/paulccg/Loyal-6GB-TQ1_0-GGUF).

[Explore all ten prompts](https://paul-cch.github.io/which-gguf/mtp-speed/) · [Open your own CSV offline](https://github.com/paul-cch/which-gguf/releases/tag/mtp-speed-v1.0) · [100 requests](../../data/loyal-mtp-timings.csv) · [Settings and results](../../data/loyal-mtp-results.json)

| Draft limit | Median decode ratio | Pooled tokens/s | Faster prompts | Accepted / proposed | Peak RAM |
|---|---:|---:|---:|---:|---:|
| Off | 1.0000 | 2.017 | — | — | 6.31 GiB |
| Built-in · 1 | 1.0196 | 2.008 | 6 / 10 | 539 / 693 | 6.62 GiB |
| Built-in · 2 | 0.9995 | 1.859 | 5 / 10 | 705 / 1,058 | 6.62 GiB |
| Built-in · 4 | 0.8660 | 1.502 | 4 / 10 | 813 / 1,666 | 6.64 GiB |
| Separate · 2 | 0.9750 | 1.838 | 4 / 10 | 705 / 1,054 | 8.01 GiB |

A ratio above 1 means faster. On the list of powers of two, decoding sped up by 17.9% with the built-in two-token draft. On the library notice it slowed by 23.3%. The generated tokens matched in both examples. At a limit of four the median decode rate fell 13.4%.

| Draft limit | Median request speed ratio | Identical outputs | Matched prompts | Median decode ratio on matches |
|---|---:|---:|---:|---:|
| Off | 1.0000 | 20 / 20 | 10 / 10 | 1.0000 |
| Built-in · 1 | 0.9957 | 16 / 20 | 8 / 10 | 1.0402 |
| Built-in · 2 | 0.9931 | 16 / 20 | 8 / 10 | 1.0516 |
| Built-in · 4 | 0.8893 | 16 / 20 | 8 / 10 | 0.9475 |
| Separate · 2 | 0.9715 | 16 / 20 | 8 / 10 | 1.0262 |

The two-token result depends on which prompts you include. Each draft setting reproduced 16 of 20 output token sequences exactly. The same two prompts changed on both repetitions, the night train story and the garden update. On the eight prompts with matching outputs, the two-token draft was 5.2% faster by the median decode ratio. That smaller group omits two slow prompts. We kept all ten for the primary comparison.

We ran 100 timed requests with llama.cpp b13638 on a Linux x86-64 CPU. We used four threads, a 2K context, F16 cache and a single slot. The [protocol](https://github.com/paul-cch/which-gguf/blob/3d4397e4d9f8a825202224a250723c34917a3a21/tools/mtp/benchmark.md#fixed-loyal-protocol) fixed the two-token comparison before the run. Each of ten prompts ran twice per setting, up to 64 tokens per request. We used greedy decoding with thinking off. Each setting in each round had a new server and one warmup.

All five settings generated 1,264 tokens each across their 20 requests. The pooled rate counts 1,244 decode steps per setting because the first token of each request comes from prompt processing. Longer requests weigh more heavily in the pooled rate. Each prompt counts equally toward the median ratio. The two statistics answer different questions.

### Check the published numbers

Run this from the repository root with Python 3.11 or newer. [The independent checker](check_timings.py) uses the CSV alone to recompute the measurements and checks them against the JSON, including the per-prompt entries. It also checks the trial order, rendered prompt digests, pinned settings and model hashes.

```sh
python3 tools/mtp/check_timings.py data/loyal-mtp-timings.csv data/loyal-mtp-results.json --loyal
```

The [browser version](../../docs/mtp-speed/timings.js) calculates the statistics from the same CSV. You can also choose your own `timings.csv`. The browser checks the columns, prompt consistency and schedule, but cannot infer your model file or hardware from a CSV. It uses the standard benchmark’s prompt labels. For a model change, confirm the hashes in your own `results.json`.

```sh
python3 tools/mtp/example.py
node tools/mtp/check_speed.cjs
python3 tools/deepseek/offline.py mtp-speed.html --page mtp-speed
```

The HTML viewer embeds the example, fonts, licenses and scripts. It can run with networking disabled. To compare both the Python and browser calculations with another run, pass its output directory to `node tools/mtp/check_speed.cjs my-test` and use the Python command above with your own paths and without `--loyal`.

## Run a quick check

Use Linux, Python 3.11 or later and [llama.cpp b13638](https://github.com/ggml-org/llama.cpp/releases/tag/b13638). Run from the repository root. Choose a new output directory. Allow enough memory for the largest setting and close other intensive programs first.

```sh
python3 tools/mtp/bundle.py
python3 dist/gguf-mtp-bench.pyz --server /path/to/llama-server \
    --embedded /path/to/model-with-mtp.gguf --quick --out first-run
```

For a separate draft, replace `--embedded` and its file with `--plain main.gguf --draft mtp.gguf`. For split models pass the first part, with the remaining parts in the same folder. The script hashes each input before it starts. Set `--threads` to change the CPU thread count from four.

Quick mode runs two prompts once per setting, in a fixed order. Use it to check that the server starts, the memory fits and proposals appear. For a balanced run, omit `--quick` and choose a new output directory. In either mode, the four settings are drafting off and a maximum of one, two or four draft tokens. The full comparison uses eight rounds, eight prompts and 64 recorded completions.

The script writes `timings.csv`, `results.json` and one checkpoint per request. It stores counts, durations and digests, with no generated prose. The JSON includes SHA-256 values of model files, the server and the program. Interrupted runs can use `--resume` after the previous server and runner have exited. Keep the same files, program, output directory and flags. The launcher checks the manifest and skips completed requests. The first request after a server restart follows a fresh warmup.

## Fixed Loyal protocol

Use the [three files and checksums from the conversion](../loyal/mtp/#use-a-local-copy). Set the CPU backend and library path as described in the [build instructions](../vision/README.md#exact-build-used-for-the-published-file). Use the packaged Linux x86-64 binary, the Haswell AVX2 backend, four CPU threads and a single slot.

```sh
python3 tools/mtp/bundle.py
python3 dist/gguf-mtp-bench.pyz --server "$LLAMA_LIB_DIR/llama-server" \
    --loyal --plain "$base" --embedded "$combined" --draft "$draft" \
    --out loyal-run
```

The five conditions are the plain TQ1_0 model without drafting, the combined model with draft limits 1, 2 and 4, and the plain model with a separate Q4_0 draft at limit 2. The combined and separate drafters have different vocabulary weights. The primary comparison is **combined at 2 versus plain**. Report the other limits and the separate draft even if the primary result is negative.

Each server uses 2,048 context tokens, F16 K and V, batch 512, microbatch 128, Flash Attention, CPU only, one slot and no repacking. Thinking, prompt caching and automatic fitting are off. The launcher renders the chat template, then posts a greedy request with temperature zero and seed 44. Every measured request can return up to 64 tokens and can stop early.

1. Use the ten fixed prompts in [bench.py](bench.py), two each for lists, code, prose, structured data and rewriting.
2. Run ten rounds. Each round visits all five settings. The first five orders are cyclic shifts of the labels in the sequence 0, 1, 4, 2, 3. The next five reverse those orders. Every setting appears twice in each position and follows every other setting twice.
3. For each round and setting, start a fresh server. Make one unmeasured request for up to 12 tokens, then two timed requests. In rounds 1 to 5 use the prompt at the round index and the prompt five positions later. Reverse the pair in the corresponding second round. This gives two measurements per prompt and setting, or 100 completions in all.
4. Require the same rendered prompt hash and prompt count in each matched comparison. Check that the server reports zero cached tokens and that returned token counts match the timing record. Retain all measured outputs, including different token sequences, in the primary timing comparison. Store only digests of the sequences.

## How to read the results

The **primary statistic** is the median across prompts of the ratio of decode rates, each relative to drafting off. A ratio above 1 means faster decoding. For each prompt and mode, sum the generated token count minus one per request, then divide by the summed decode seconds. The first token comes from the last prompt batch. This follows [llama.cpp’s rate definition](https://github.com/ggml-org/llama.cpp/blob/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098/tools/server/server-common.h#L501-L521).

Also report the pooled decode rate, the count of prompts with higher throughput and the median per-prompt ratio of baseline request duration to test duration. Request time runs from the client’s completion call through the full response, including prompt processing. It excludes template rendering, model loading and warmup. Early stopping can change the amount of work.

Count exact sequence matches by comparing SHA-256 digests of the same JSON token-list representation within each round. Report a secondary median restricted to prompts with matching outputs on both repetitions. If none qualify, leave it empty. Count accepted proposals over all proposals. Show the largest observed Linux server RSS high-water mark, including model mappings and warmup.

The test covers a small set of short single-user requests on one machine. It cannot establish accuracy, long-context performance or throughput on other hardware. Host activity, scheduling and clock speed can affect the measurements.
