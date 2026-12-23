# Does MTP make this model faster on my CPU?

A prediction head adds memory and work. A draft can pay for that work when the main model accepts enough of its proposals. The balance depends on the CPU, model, prompt and runtime.

This is the protocol for the [Loyal 6GB experiment](../loyal/mtp/). It also includes a smaller test for your own GGUF. The script starts one local server at a time through a private Unix socket. It makes no downloads. Use trusted model files and a trusted llama-server binary.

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
