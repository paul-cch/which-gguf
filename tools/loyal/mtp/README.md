# Add multi-token prediction to Loyal 6GB

[Compare the RAM plans](https://paul-cch.github.io/which-gguf/loyal-6gb/#mtp) · [Get the combined GGUF](https://huggingface.co/paulccg/Loyal-6GB-MTP-GGUF) · [How the plain conversion works](../)

The 6.16 GB file already declares a next-token prediction layer in its metadata. It has no weights for that layer. To run multi-token prediction (MTP), we add block 64 from [ggml-org’s Q4_0 Qwen3.8-27B draft](https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF/tree/04022f64f79dd60cc01a1916a0021683f6bf5a06). The draft reuses the main model’s embedding and output matrices. It keeps its own final normalization tensor, `blk.64.nextn.shared_head_norm.weight`. The [llama.cpp graph](https://github.com/ggml-org/llama.cpp/blob/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098/src/models/qwen35.cpp#L687-L702) prefers this tensor over the main model’s output norm.

| One copy of each file | Disk bytes | Planned buffers at 2K |
| --- | ---: | ---: |
| Plain Loyal TQ1_0 | 6,163,725,152 | 6.04 GiB |
| Combined model, MTP off | 6,402,709,280 | 6.04 GiB |
| Combined model, MTP on | 6,402,709,280 | 6.28 GiB |
| Plain + separate ggml-org draft | 7,843,997,088 | 7.61 GiB |

These figures use llama-server b13638 on CPU, one sequence, no repacking, Flash Attention, F16 KV and at most two draft tokens. Only the combined file can use this prediction block without a second file. A separate draft uses its own vocabulary weights and can make different proposals.

## Use a local copy

Use Node.js 22 or later. Give the output a new name and allow 7 GB free. The first input can be [Loyal’s original](https://huggingface.co/LoyalAI/loyal-6gb/tree/5a1e0aadca6e25468146e0ef18e1f191102de693) or [the stock conversion](https://huggingface.co/paulccg/Loyal-6GB-TQ1_0-GGUF).

```sh
node docs/loyal-6gb/add-mtp.mjs Loyal-6GB-TQ1_0.gguf Loyal-6GB-TQ1_0-MTP.gguf --download
```

[The Node tool](../../../docs/loyal-6gb/add-mtp.mjs) and [the browser worker](../../../docs/loyal-6gb/worker.mjs) use [the same code](../../../docs/loyal-6gb/mtp.mjs). Only the explicit download option fetches weights. It requests bytes 1,441,288,768 through 1,680,271,935 inclusive. An unexpected range response stops conversion. For offline use, replace `--download` with the full draft path or an exact copy of the range. Only the range is read from the draft. The local input is checked in full.

The converter writes the 15 directory entries into a new header. GGUF tensor offsets are relative to the data area, so the existing 851 entries need no offset changes. The header grows by 960 bytes. The predictor adds 238,983,168 tensor bytes. The converter checks 368 chunks of Loyal data, including the header edits, and 15 chunks of prediction data. Two independent builds produced the following digests.

| File | SHA-256 |
| --- | --- |
| Plain TQ1_0 | `a1affbb388bcb199bb728271bf091f2bc1dba11fe6da183c06ccc01dcb0a3b1f` |
| Q4_0 full draft | `98a72f16e648f77e15b3dcfc7828702e2211f05b95777cb27dc85cb87e621db4` |
| Q4_0 prediction block | `fc5c67656526936b6bd235506f3dae1ce26a2ecad6b76087b4fc88f18ecffae9` |
| Combined TQ1_0 + MTP | `e0bd18e63f0930f6714c7443fc4784244367e18b1cc11a4292220f566ae2d205` |

## Reproduce the conversion and checks

Use a fresh work directory on Linux. Follow [the build instructions](../../vision/README.md#exact-build-used-for-the-published-file) for the b13638 headers, Python 3.12 environment, CPU binaries and `WORKDIR`, `LLAMA_LIB_DIR`, `LD_LIBRARY_PATH` and `GGML_BACKEND_PATH`. Run these commands from the repository root. You need about 15 GB free for the three model files.

```sh
export PYTHONPATH="$WORKDIR/llama.cpp/gguf-py"
tools/loyal/mtp/build.sh
d="$WORKDIR/loyal-mtp"
base="$d/Loyal-6GB-TQ1_0.gguf"
draft="$d/mtp-Qwen3.8-27B-Q4_0.gguf"
combined="$d/Loyal-6GB-TQ1_0-MTP.gguf"
curl -fL https://huggingface.co/paulccg/Loyal-6GB-TQ1_0-GGUF/resolve/v1.0/Loyal-6GB-TQ1_0.gguf -o "$base"
curl -fL https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF/resolve/04022f64f79dd60cc01a1916a0021683f6bf5a06/mtp-Qwen3.8-27B-Q4_0.gguf -o "$draft"
python3 tools/loyal/mtp/layout.py "$base" "$draft" > "$d/mtp.json"
cmp "$d/mtp.json" docs/loyal-6gb/mtp.json
node --test tools/loyal/test-fold.mjs tools/loyal/mtp/stream.test.mjs
node docs/loyal-6gb/add-mtp.mjs "$base" "$combined" "$draft"
python3 tools/loyal/mtp/verify.py "$base" "$draft" "$combined"
"$d/plan" "$base" "$combined" "$draft" > "$d/memory.csv"
cmp "$d/memory.csv" data/loyal-mtp-memory.csv
python3 tools/loyal/mtp/export.py | cmp - docs/loyal-6gb/mtp-memory.json
```

[layout.py](layout.py) checks the source hashes and compares all 20 architecture and 13 tokenizer entries as serialized bytes. [verify.py](verify.py) opens the three files with gguf-py. It compares field digests, tensor names, types, dimensions and every byte of the 866 tensor payloads against the appropriate source. It also checks the [individual digests](../../../data/loyal-mtp-tensors.json) and [totals](../../../data/loyal-mtp-verification.json).

## Buffer accounting

[plan.cpp](plan.cpp) initializes no-allocation contexts in the official CPU library. The main sequence permits one output plus the draft limit. The draft permits one output and has no recurrent rollback. The two share a CPU compute buffer, so we count the larger compute requirement. We count the main weights once and add draft model bytes only for the separate file. Activating MTP in the combined file increases the main model allocation by exactly the prediction tensor size. Deactivating MTP skips the block.

[export.py](export.py) checks all [192 rows](../../../data/loyal-mtp-memory.csv) against tensor sizes and the earlier [plain model plans](../../../data/loyal-6gb-memory.csv). A draft KV entry uses two F16 arrays of four heads each, at 256 values per head. The draft cache therefore adds 4,096 bytes per context token even if the target cache is compressed. Drafting also requires rollback space for the main model’s recurrent layers.

We checked three configurations on a running four-thread server using the [guide command](https://paul-cch.github.io/which-gguf/loyal-6gb/#mtp) with a private Unix socket and verbosity 4. We tested the combined file with and without MTP at 2K F16, plus 8K Q8_0 with a three-token draft limit. The logged weight, context and shared compute sizes agreed with the plans to the log’s 0.01 MiB precision. Q8_0 included a 4.25 MiB rotation buffer. Process RSS also includes output buffers, mapped pages, tokenizer state and other runtime allocations.

[Upstream MTP graph](https://github.com/ggml-org/llama.cpp/blob/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098/src/models/qwen35.cpp) · [Draft context construction](https://github.com/ggml-org/llama.cpp/blob/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098/common/speculative.cpp) · [Server output limits](https://github.com/ggml-org/llama.cpp/blob/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098/tools/server/server-context.cpp)

## Initial generation check

The [six pilot records](../../../data/loyal-mtp-pilot.json) use a Linux AVX2 CPU, two threads, 2K context, a 512-token batch, a 128-token microbatch, no repacking, no prompt cache, no warmup and F16 KV. We rendered the model’s chat template with thinking off, then requested greedy completions with seed 44. We hashed the JSON list of returned token IDs, including any end marker.

| Prompt | Limit | Tokens | Combined, accepted / proposed | Separate, accepted / proposed |
| --- | ---: | ---: | ---: | ---: |
| What is 17 + 25? Reply with just the number. | 12 | 3 | 2 / 2 | 2 / 2 |
| List the numbers 1 to 25 separated by commas. Return only the list. | 32 | 32 | 20 / 21 | 20 / 20 |

The model returned 42 and began counting correctly. The second completion hit its limit. Each prompt produced the same token IDs under all three conditions. Peak server RSS was 6.24 GiB plain, 6.61 GiB combined and 8.00 GiB separate. These checks cover very short prompts and provide no speed or general quality estimate.

## Did the combined model run faster?

In [100 timed requests](../../mtp/benchmark.md#loyal-6gb-results), a limit of two changed median decode speed by less than 0.1% compared with the plain file. A limit of four slowed it by 13.4%. This run used four threads and a warmup. [Compare the ten prompts](https://paul-cch.github.io/which-gguf/mtp-speed/) or [download the offline viewer](https://github.com/paul-cch/which-gguf/releases/tag/mtp-speed-v1.0).

The weights retain [Apache 2.0](https://huggingface.co/paulccg/Loyal-6GB-MTP-GGUF/blob/main/LICENSE). See [NOTICE](https://huggingface.co/paulccg/Loyal-6GB-MTP-GGUF/blob/main/NOTICE) for sources, changes and credit to Mogra AI. The converter and measurement tools use the repository’s MIT license.
