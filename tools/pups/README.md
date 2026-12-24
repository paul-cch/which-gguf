# Pack of Pups in three GGUF files

This converter reads [Loyal AI’s compressed Pack of Pups checkpoint](https://huggingface.co/LoyalAI/Pack-of-Pups/tree/0fd0bfd5114e9bb85a1423a2908c6eac22ccdc66) directly. It never writes an expanded BF16 copy. The three parts total **15,998,993,952 bytes**. Point llama.cpp at the first part and keep the other two beside it.

Part | Contents | Bytes
:-- | :-- | --:
1 | Tokenizer, metadata and 761 shared tensors | 1,871,985,184
2 | 120 routed expert tensors | 9,646,908,224
3 | One ternary lookup table | 4,480,100,544

The model has a 35B mixture of experts based on Qwen4-35B-A3B and another 20.48 billion entries in its per-layer embedding table. llama.cpp counts all 55,518,065,792 entries. The table supports memory mapping, so the number of pages in RAM depends on the text and the operating system. The files alone tell you little about peak RAM use.

The lookup table survives the conversion exactly. **The rest of the model changes.** Use the [paired test](evaluation.md) to compare predictions against another GGUF. The conversion targets text generation. It includes neither a vision encoder nor an MTP layer.

Already downloaded the original and seeing `blobs/SHA256SUMS`? [Run Loyal’s unpacker from the Hugging Face cache](cache.md) without copying the weights.

## What ran on a CPU?

We ran the three files together on unmodified llama.cpp b13638 for Linux. The server peaked at **11.48 GiB** for six short requests at 2K with an F16 cache. The [full allocation plan](../../data/pack-of-pups-server.csv) counts 15.03 GiB at that setting, including the entire 4.17 GiB lookup table. A short chat touches only some of its pages. Neither number guarantees that longer chats will fit.

| Same prompts and text | IQ2_XS Mix | [Hugme06 Q2_K](https://huggingface.co/Hugme06/Pack-of-Pups-GGUF/tree/364d0f8aa8e71092dfddc8c2fe13369fb9beda31) |
| --- | ---: | ---: |
| Download | 16.00 GB | 18.64 GB |
| Peak server RAM in the chat checks | 11.48 GiB | 13.63 GiB |
| Chat and function checks passed | 6 of 6 | 6 of 6 |
| WikiText-2 perplexity | 10.62 | 10.78 |
| Lower loss in paired passages | 9 of 16 | 7 of 16 |
| First choice matched the text | 2,068 of 4,096 | 2,079 of 4,096 |

The [predeclared comparison](https://github.com/paul-cch/which-gguf/blob/98a25aec8479bafbc0ddf460f8d57c0d6c1fa9dc/tools/pups/evaluation.md) gave a perplexity ratio of 0.9852, mixed IQ2 divided by Q2_K. It ranged from 0.854 to 1.089 across the [16 passages](../../data/pack-of-pups-predictions.csv). The top token changed on 957 predictions. Mean KL divergence was 0.3015 nats from Q2_K to IQ2_XS Mix and 0.3042 the other way. Both conversions change the weights. We can't attribute the differences to any one format or infer general chat quality.

### Check the numbers without downloading model weights

From the repository root, use Python 3.12 to recompute the [summary](../../data/pack-of-pups-results.json) from the published measurements. You need only the standard library.

```sh
python3 tools/pups/paired_scores.py data/pack-of-pups.json \
  data/pack-of-pups-chat.json data/pack-of-pups-predictions.csv \
  data/pack-of-pups-results.json
```

The [file manifest](../../data/pack-of-pups.json), [conversion audit](../../data/pack-of-pups-audit.json) and [chat checks](../../data/pack-of-pups-chat.json) identify the exact inputs, software and outcomes. Chat answers, text and logits stay out of the reports.

## How it works

1. [metadata.py](metadata.py) reads the original tokenizer, merges, added tokens, chat template, sampling defaults and 40-layer architecture. It copies the lookup multipliers, vocabulary sizes and offsets as integers. Floating-point rounding here could send a token to the wrong row.
2. [trunk.py](trunk.py) maps and combines the shared projections. Normalization, router and selected recurrent tensors use F32. Output, lookup key and value, and full-attention K and V use Q6_K. Full-attention Q and output use Q5_K, the indexer uses Q8_0 and the remaining matrices use Q4_K.
3. [expert.cpp](expert.cpp) unpacks five ternary values per byte. It reconstructs the scales using the stored steps, group codes and count of nonzero values in each group of four. It applies the original sign vector and a normalized 512-point Sylvester Hadamard transform in FP32 to recover the Qwen4 basis. [experts.py](experts.py) encodes gate and up projections in IQ2_XS and down projections in IQ2_S. It records a digest for each of the 480 slices as it goes.
4. [table.py](table.py) processes the 128 compressed lookup shards one at a time. Every decoded PTQ1_0 entry must match the source ternary value multiplied by its FP16 row scale. [check_lookup.py](check_lookup.py) works in the other direction with NumPy alone. It reconstructs each original shard byte for byte and checks its SHA-256 against Loyal’s manifest.

The [two importance matrices](imatrices.json) come from [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad) and [bartowski](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF/tree/beca70cfdea28322e3ed11e224848936fb0ccfc6). We use Unsloth’s Qwen4 measurements to guide expert quantization and shared matrices where available. We also measure expert weight error with bartowski’s weights. Both are proxies from the parent model. Neither measures how well Pack of Pups answers questions.

## Rebuild from the compressed checkpoint

Use Linux x86-64 with AVX2, a C++17 compiler and Python 3.12. Allow about 40 GiB of free disk for the compressed inputs, libraries, output and working space. The conversion can take hours. Run from the repository root in a fresh directory for `WORKDIR`. The download steps read public files from the Hub and verify their hashes. No checkpoint Python code runs.

```bash
set -euo pipefail
umask 077
export WORKDIR="$PWD/.work" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m pip install -r tools/requirements.txt numpy==2.5.5 safetensors==0.8.0 ml_dtypes==0.7.0 tqdm PyYAML
tools/build-planner.sh
```

Follow [the official b13638 binary extraction steps](../vision/README.md#exact-build-used-for-the-published-file) in the same shell to set `LLAMA_LIB_DIR`, `LD_LIBRARY_PATH` and `GGML_BACKEND_PATH`. CPU backends, compiler optimizations and quantizer versions can affect output bytes.

```bash
export PYTHONPATH="$WORKDIR/llama.cpp/gguf-py"
p="$WORKDIR/pups"
t=tools/pups
"$t/build.sh"
python3 "$t/fetch_inputs.py" --download
python3 "$t/pilot.py"
python3 "$t/trunk.py"
python3 "$t/experts.py" --threads 2
python3 "$t/table.py" --download
```

Without `--download`, the input tools only use files already present. If an expert or lookup conversion stops early, check that its writer has exited and the final shard is absent. Add `--resume` to that command to verify and reuse completed slices. The program checks the input and implementation hashes before continuing.

## Audit the three parts

[The shared-weight audit](audit_shared.py) checks all 248,320 token IDs and all 26,702,976 F32 values. It samples 3,815 rows across the other 406 tensors. [The expert audit](audit_experts.py) checks all slice hashes and samples nine rows per slice. It compares the fast inverse transform with a dense Hadamard matrix and checks the re-encoded bytes. The sampling check covers 6,635,520 of the 32,212,254,720 routed weights. The lookup check covers every one of the 20,480,458,752 entries.

```bash
python3 "$t/audit_shared.py" > "$p/shared-audit.json"
python3 "$t/audit_experts.py" > "$p/experts-audit.json"
python3 -I "$t/check_lookup.py" "$p/Pack-of-Pups-IQ2_XS-Mix-00003-of-00003.gguf" \
  "$p/in/SHA256SUMS" > "$p/reverse.json"
python3 "$t/manifest.py" --build "$p" --planner "$WORKDIR/planner" \
  --out "$p/report" --fetch-headers
(cd "$p" && sha256sum -c report/SHA256SUMS)
```

The manifest step retrieves only the four headers of [Hugme06’s Q2_K comparison](q2-k.json) and uses sparse files to plan its memory. Supply `--peer /path/to/complete/ggufs` instead to use existing files. The planner records one CPU sequence, Flash Attention, 512-token batches, 128-token microbatches and both K and V in the listed format. Each total includes the whole lookup table and any repacked weights. The repack column is already part of model memory. The planner excludes OS and application overhead.

### Match the chat command

Use [server.cpp](server.cpp) to measure one llama-server slot with four CPU threads, no weight repacking and one output position. This is the [b13638 server setting](https://github.com/ggml-org/llama.cpp/blob/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098/tools/server/server-context.cpp#L50-L70) with no speculative decoding. The 48 plans above let llama.cpp choose the output buffer size. The server often reserves less compute memory.

```bash
"$t/build-server.sh"
python3 "$t/server_plans.py" --build "$p" --planner "$p/server-plan" \
  --report "$p/report" --out "$p/report/pack-of-pups-server.csv"
```

The [validator](server_plans.py) checks 144 plans. It pairs each choice of F16, Q8_0 and Q4_0 for keys with all three formats for values, for both models at eight context lengths. It compares all 48 equal-format cache allocations with the first planner and checks that the two separate cache changes add up to the mixed result. The widths of the key and value caches can differ. Exchanging their formats can therefore change the memory requirement. These estimates include every row in the lookup table. They don’t predict how many will stay in physical RAM or how compression affects accuracy.

## Compare the two models

Install the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) for the comparison download. The [protocol](evaluation.md) specifies all six chat and tool prompts, the 16 text windows and the scoring rules. A full rerun needs both models on disk, a further 11 GiB of private working space and enough RAM for the larger model. Keep the four Q2_K files and three mixed IQ2 files together under `$p`. The following commands obtain the same [WikiText-2 test split](../cache_study/README.md#data-credit) used by llama.cpp and verify it before scoring.

```bash
"$t/build-predict.sh"
hf download Hugme06/Pack-of-Pups-GGUF --revision 364d0f8aa8e71092dfddc8c2fe13369fb9beda31 \
  --include 'Pack-of-Pups-Q2_K-*.gguf' --local-dir "$p"
curl -fL 'https://huggingface.co/datasets/ggml-org/ci/resolve/927b3642933080f1b0e811e2f916e14c292992f9/wikitext-2-raw-v1.zip' -o "$p/text.zip"
echo "ef7edb566e3e2b2d31b29c1fdb0c89a4cc683597484c3dc2517919c615435a11  $p/text.zip" | sha256sum -c -
unzip -p "$p/text.zip" wikitext-2-raw/wiki.test.raw > "$p/wiki.test.raw"
args=(--files "$p" --private "$p/private" --manifest "$p/report/pack-of-pups.json")
python3 "$t/evaluate.py" "${args[@]}" chat --server "$LLAMA_LIB_DIR/llama-server"
python3 "$t/evaluate.py" "${args[@]}" score --predict "$p/predict"
tokens=$(python3 -c 'import json,sys; a,b=[json.load(open(k))["tokens"] for k in sys.argv[1:]]; assert a==b; print(a)' "$p/private/"{q2_k,iq2_mix}.json)
python3 "$t/paired_scores.py" "$p/report/pack-of-pups.json" "$p/private/chat.json" \
  "$p/private/predictions.csv" "$p/report/results.json" --tokens "$tokens"
```

Omit `--tokens` to check an existing results file. The summary recomputes perplexity from the total loss, checks paired input hashes and counts changed top predictions once per pair. It reports KL in each direction and keeps failed probes. Keep all logs, captured logits, text and answers private.

## Credit and license

Original model by Loyal AI, based on Qwen4-35B-A3B by Alibaba Cloud. Copyright 2026 Alibaba Cloud. The [Apache License 2.0](https://huggingface.co/LoyalAI/Pack-of-Pups/blob/0fd0bfd5114e9bb85a1423a2908c6eac22ccdc66/LICENSE) applies to the model. The mixed-precision conversion, tokenizer changes and GGUF packaging are by paulccg. Include the license and change notice when redistributing the model. WikiText-2 and its original authors retain [their own terms and credits](../cache_study/README.md#data-credit).
