# How much context does each llama-server chat get?

[Calculate context per slot](https://paul-cch.github.io/which-gguf/context-length/slots/) · [Read a log in your browser](https://paul-cch.github.io/which-gguf/context-length/slots/#log) · [Download the offline calculator](https://github.com/paul-cch/which-gguf/releases/download/server-slots-v1.0.0/server-slots.html)

On llama.cpp b13638, adding `-np 4` to `-c 8192` cut one request’s window from 8,192 to 2,048 positions. Both settings started four slots. The difference was how those slots shared the KV cache.

| Flags | Slots | Total positions | Limit per request | Layout |
| --- | ---: | ---: | ---: | --- |
| `-c 8192` | 4 | 8,192 | 8,192 | Shared |
| `-c 8192 -np 4` | 4 | 8,192 | 2,048 | Separate |
| `-c 8192 -np 4 --kv-unified` | 4 | 8,192 | 8,192 | Shared |
| `-c 8192 -np 3 --no-kv-unified` | 3 | 8,448 | 2,816 | Separate |
| `-c 8193 -np 4 --no-kv-unified` | 4 | 9,216 | 2,304 | Separate |

Each model gave these same limits. With 512 positions for the reply and one spare, an otherwise empty 8,192-position pool can take a 7,679-token input. If four independent chats need equal shares at once, budget for 1,535 input tokens each. Count the formatted prompt, including tools and earlier turns. Include any reasoning in the reply budget.

For **four independent 8K windows**, check your model limit and memory first. This command requests 32,768 positions in total.

```sh
llama-server -m ./model.gguf --fit off --no-context-shift -c 32768 -np 4 --no-kv-unified
```

## Check a running server

Download [check-slots.py](https://github.com/paul-cch/which-gguf/releases/download/server-slots-v1.0.0/check-slots.py). Use Python 3.11 or later. No packages or model download are required.

```sh
python3 -I check-slots.py --log server.log --reply 512
python3 -I check-slots.py --port 8080 --json
```

The first command reads a saved UTF-8 startup block up to 4 MiB. Use `--log -` for stdin. Include the final `initializing, n_slots` line. The `llama_context` lines add the KV pool size and the size of one stream. The `print_info: n_ctx_train` line gives the model limit. Use a single load if the server restarted.

The second command queries only `/props` and `/v1/models` on 127.0.0.1. Use one running model without a router or API key. The reader sends no generation request and follows no redirects. A log works for a protected server. The endpoints establish the slot count and request limit. They leave the effective KV layout uncertain, so the JSON leaves `pool`, `sequence` and `unified` null.

Paste the JSON or startup lines into the [local reader](https://paul-cch.github.io/which-gguf/context-length/slots/#log). The page keeps the log separate from the calculator. Its share link includes only the planner settings. You can also disconnect and open the standalone HTML.

## Four prompts

What happens if each request fits by itself and they run out of space together? We used one native `/completion` call containing four token arrays. Each requested 16 output tokens. Every row below used SmolLM2 135M with `-c 1024`, F16 KV, default preemption and no context shifting. [Try the four input patterns](https://paul-cch.github.io/which-gguf/context-length/slots/#busy).

| Input tokens per prompt | Automatic slots or explicit shared KV | Separate slots or shared KV capped at 256 |
| --- | --- | --- |
| 239 each | 16 each, no pause | 16 each |
| 248 each | 16 each, one pause and 255 tokens recomputed | 8 each, all marked truncated |
| 320 each | 16 each, one pause and 63 tokens recomputed | HTTP 400 |
| 512, 128, 64 and 32 | 16 each, no pause | HTTP 400 |

The uneven batch used 736 input tokens. It fit easily in the shared pool, but the first input alone exceeded a separate slot. HTTP 400 describes the batch response. We didn’t count individual completions in those batches.

When the unified cache filled, the server paused one request, freed its cells and waited for space. The log reported how many tokens it recomputed before resuming. We checked each pause against `llamacpp:kv_preemptions_total` and `llamacpp:kv_preempted_tokens_total` from `/metrics`. Both repetitions of the 16 tests produced the same report. These counts depend on the input order, model, batch settings and scheduler. They say nothing about answer quality or throughput.

[Batch results](../../data/server-slots/four-prompts.json) · [Preemption code](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/tools/server/server-context.cpp#L4995-L5061) · [Counter definitions](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/tools/server/server-task.cpp#L1705-L1712)

## Why leave one position spare?

We sent four single-prompt requests at each of three slot limits, 256, 300 and 512. The shortest example shows why the calculator leaves a spare position when context shifting is off.

| Input | Requested | Returned | Result |
| ---: | ---: | ---: | --- |
| 256 | 1 | — | HTTP 400 |
| 255 | 2 | 1 | Truncated |
| 252 | 4 | 4 | Truncated |
| 252 | 3 | 3 | Complete |

The server [rejects an input at the limit](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/tools/server/server-context.cpp#L4419-L4428). Its [context check comes before the output count check](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/tools/server/server-context.cpp#L2452-L2466). A full-length reply can still carry `truncated: true`. The calculator subtracts one position to avoid that flag.

## How to reproduce the measurements

Use Linux, Python 3.11+ and [llama-server b13638](https://github.com/ggml-org/llama.cpp/releases/tag/b13638). Download [probe_slots.py](https://github.com/paul-cch/which-gguf/releases/download/server-slots-v1.0.0/probe_slots.py) and [four_prompts.py](https://github.com/paul-cch/which-gguf/releases/download/server-slots-v1.0.0/four_prompts.py) into the same directory. Check the [file hashes](https://github.com/paul-cch/which-gguf/releases/download/server-slots-v1.0.0/SHA256SUMS). The measurement scripts require one of these exact local files.

| File | Size | Allocation checks | Recorded result |
| --- | ---: | ---: | --- |
| [SmolLM2 135M Q4_K_M](https://huggingface.co/unsloth/SmolLM2-135M-Instruct-GGUF/blob/9e6855bc4be717fca1ef21360a1db4b29d5c559a/SmolLM2-135M-Instruct-Q4_K_M.gguf) | 105 MB | 20 | [JSON](../../data/server-slots/smol-135.json) |
| [Qwen2.5 0.5B Q4_K_M](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/blob/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf) | 491 MB | 14 | [JSON](../../data/server-slots/qwen25-05.json) |
| [Qwen3.5 0.8B Q4_K_M](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/blob/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0/Qwen3.5-0.8B-Q4_K_M.gguf) | 533 MB | 14 | [JSON](../../data/server-slots/qwen35-08.json) |

```sh
python3 -I probe_slots.py ./SmolLM2-135M-Instruct-Q4_K_M.gguf --save smol.json
python3 -I four_prompts.py ./SmolLM2-135M-Instruct-Q4_K_M.gguf --save batch.json
```

Use a fresh output name each time. Pass `--server /path/to/llama-server` if needed. The scripts use private Unix sockets and one CPU thread. They run the model on the local CPU with no offload, a 512-token batch, a 128-token microbatch, Flash Attention, F16 KV, `--fit off`, `--cache-ram 0` and `--no-context-shift`. They never fetch weights.

The allocation check started a fresh server for each setting. All 48 startup logs matched `/props`, `/v1/models` and the 168 individual entries from `/slots`. The 12 single-prompt checks used the last three SmolLM2 starts. The separate four-prompt experiment started a fresh server for each batch. Each array repeated a distinct token ID. All generation used greedy decoding with EOS ignored and prompt caching disabled. We recorded lengths and counters only.

On Qwen3.5 at 8,192 positions, one and four slots used **96 MiB of KV**. The recurrent buffer rose from **19.27 to 77.06 MiB**. These are individual CPU buffers. Total memory also includes weights, scratch space and other allocations. We didn’t test GPUs.

[48 checks as CSV](https://github.com/paul-cch/which-gguf/releases/download/server-slots-v1.0.0/server-slots.csv) · [Environment, file hashes and log examples](../../data/server-slots/setup.json)

## Calculator rules

1. [Automatic parallelism](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/tools/server/server.cpp#L151-L174) chooses four slots and enables unified KV, even with `--no-kv-unified`. Specify `-np` to force separate slots.
2. With `--kv-unified-per-slot 3072` and four slots, omitting `-c` allocated 12,288 positions. [Explicit `-c 0`](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/common/arg.cpp#L1680-L1697) used the model’s training context instead, 8,192 on SmolLM2. Both limited each chat to 3,072.
3. [Round the pool up](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/src/llama-context.cpp#L464-L481) to a multiple of 256. For separate slots, divide by the slot count, discard the fraction and round each stream up to a multiple of 256. The allocated pool is the sum of those streams.
4. [Limit each request](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/tools/server/server-context.cpp#L5485-L5492) to the smallest of the stream size, any explicit cap and the model training context. Set the calculator’s model limit to the value for your GGUF.

The planner assumes a single decoder-only text model, fixed allocation and standard sampling. Automatic fitting, encoder-decoder models, guided generation, architectures that force unified KV and other server builds can behave differently. Always check the running server.

From the repository root, verify the recorded data and build the offline file without running a model.

```sh
python3 -I tools/slots/build_slots.py --offline server-slots.html
python3 -I tests/test_server_slots.py
node --test tests/server-slots.test.js
```
