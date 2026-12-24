# How many tokens fit in RAM?

[Open the calculator](https://paul-cch.github.io/which-gguf/context-length/) · [Get the native plans](../../data/context_grid.parquet) · [Check 18 real launches](../../data/context-loaded.csv)

On a 16 GiB computer with 3 GiB kept free, the plan for [Glimmer UD-IQ3_XXS](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/blob/3fd47b689ebdc2e160b537717cae869a85e1811a/Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf) reaches 51,968 chat tokens with F16 keys and values. With Q8 keys and Q4 values, the same weights fit a planned window of 133,376 tokens. Both numbers include the reply. A smaller cache can change the answers.

Run this from a checkout with Python 3.10+ to compare all supported cache pairs. No network or weights are needed.

```sh
model=unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-IQ3_XXS
python3 which_gguf_context.py "$model" -m 16 --reserve 3 --offline
python3 which_gguf_context.py "$model" -m 16 --kv q8_0:q4_0 -c 6321 --offline --json
python3 which_gguf_context.py "$model" -m 20 --mode batch --offline --csv > scoring.csv
```

The second command checks 6,400 tokens, the next whole step. The JSON reports the aligned length, the requested length, the longest fit, the bytes left or missing and the exact source files. A null `max_tokens` means nothing on the grid fits. The CSV covers every length even when a plan exceeds the budget.

## What counts toward the total?

Each mode counts model buffers, context state and compute buffers. The model figure already includes repacked weights. Context includes the KV cache, rotation matrices and any recurrent state. The settings use one CPU sequence, Flash Attention, two threads, a batch of 512, a microbatch of 128 and the default sliding window.

| Mode | Compute allocation | Additional memory | What the number is for |
|---|---|---|---|
| `chat` | One output | One row of vocabulary scores | One text conversation with llama-cli |
| `library` | Default batch | None | Comparing with the original picker |
| `batch` | Default batch | 512 rows plus half a window of scores | One chunk with llama-perplexity b13638 |

A row holds one 32-bit score for every vocabulary entry. At 6,400 tokens on Glimmer, the half-window copy takes 3,200 × 202,048 × 4 bytes, or 2.41 GiB. Even 2,048 tokens exceed the 16 GiB scoring budget in the example with Q8 keys and Q4 values. Raising the budget to 20 GiB while keeping the same reserve allows 11,008 tokens.

The [released scorer](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/tools/perplexity/perplexity.cpp#L464-L619) reserves a full window of scores in virtual memory. Only the half it writes contributes to this estimate. A machine with strict allocation limits can still refuse the larger reservation. The calculation uses the default stride, a single chunk and no saved logits. The suggested command expects `CORPUS` to point to a local text file that tokenizes to at least twice the context length. [See how one change to the scorer affected peak memory](scoring.md).

All three totals describe CPU allocations. Real process peaks vary with the text, OS, compiler, backend and version. The calculator excludes images, adapters, drafts and GPU offload. Reaching a length in the table tells you nothing about recall or answer quality at that length.

## Why check every step?

The pinned [llama.cpp code](https://github.com/ggml-org/llama.cpp/blob/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098/src/llama-context.cpp#L464-L475) rounds a single sequence up to a multiple of 256. The search starts at 2,048 and advances by 256 to the lower of the declared context and 262,144. A result at this ceiling can leave longer windows untested.

1. **Sliding windows change the growth rate.** The [sliding cache](https://github.com/ggml-org/llama.cpp/blob/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098/src/llama-kv-cache-iswa.cpp#L69-L78) includes room for the microbatch. The first 256 tokens above 2,048 on Glimmer cost 13 MiB of F16 context state. The next 256 cost 3.25 MiB. From 2,304 on, 39 layers reuse 87.75 MiB. The remaining 13 add 13,312 bytes per token in total.
2. **A longer context can use less RAM.** With Glimmer UD-Q5_K_L and Q8 keys and values, the step from 64,000 to 64,256 tokens adds 1,810,432 bytes to context storage but cuts batch compute by 3,342,336 bytes. Stopping at the first over-budget step can miss a later fit. When `noncontiguous_fit` is true, check any shorter length explicitly.

## Which numbers were measured?

The [catalog](../../docs/catalog.json) groups 2,185 builds into 91 profiles with identical context and batch compute allocations at the original power-of-two lengths. The [mixed plans](../../docs/kv-cache/memory.json) use the same groups. Each file keeps its own model and repack sizes. We ran the pinned native planner twice, once with the default output limit and once with a single chat output.

1. The first file in catalog order represents each profile. For each of these 91 files we measured every supported cache pair at every 256-token step. That gives 467,277 combinations, each with a chat and batch reading. We checked the batch results against the original plans at every shared length.
2. For each of the other 2,094 builds, we checked every pair at the first and last new length and at one length in each half of the new range. The repository, revision and quantization determine those two choices. We removed duplicate lengths and used 2,048 for models limited to 2,048. This gave 73,824 checks in each mode.
3. When any check disagreed, we measured that file at every length in both modes. We found 26 files with different chat compute allocations. The browser and CLI look them up by all the file digests in shard order.
4. For the other 2,068 builds, intermediate lengths outside those checks use their profile’s context and compute allocations. A difference at an untested length is possible. The calculator uses 13,044,885 combinations of build, length and cache settings in total.

| File group | Builds with separate plans | Extra chat compute vs. representative |
|---|---:|---:|
| ggml-org Qwen3.5-0.8B, Q8_0 and BF16 | 2 | 5,316,608 bytes |
| Unsloth Gemma 3n E4B, all indexed formats | 24 | 17,432,576 bytes |

Across the 44,442 combinations on these 26 builds, the context and batch compute figures matched the representative. Only chat compute changed. There are 25 distinct file digests. [Gemma 3n E4B](https://huggingface.co/unsloth/gemma-3n-E4B-it-GGUF/tree/90fa8b0e431faeae50c305828bc260d6f71720e1) uses the same bytes under the Q2_K and Q2_K_L labels. Both remain selectable.

The [Parquet file](../../data/context_grid.parquet) contains 584,607 measured combinations of repository, revision, label, length and cache settings after removing 936 repeated checks. Each row has both sets of compute bytes. Output allocations, copied scores and totals are calculated from the readings and vocabulary sizes.

Use `representative` or `build_specific` to select files with a full grid. Other rows are spot checks. For an arbitrary file, the [calculator](https://paul-cch.github.io/which-gguf/context-length/) and [Python command](../../which_gguf_context.py) resolve the file’s complete series and add its own model bytes. Taking the maximum over a few spot checks would underestimate the available context.

## Reproduce the plans

Use Python 3.12 from the repository root. Check the published tables, browser index and chat logs summary without downloading any model weights.

```sh
python3 -m pip install -r tools/requirements.txt
python3 tools/cache_study/context_export.py
python3 tools/cache_study/score_summary.py
python3 tools/cache_study/verification_tables.py
python3 tools/hub_files.py dataset
python3 -m unittest discover -s tests -p 'test_context*.py'
```

The Hub viewer uses one file format across the dataset. Its `context_loaded` and `scoring_memory` tables contain the same rows as the two CSV downloads. Run `python3 tools/cache_study/verification_tables.py --write` after updating those CSVs. The script compares every column and value with the originals.

For a fresh measurement, build the [native planner](../build-planner.sh) on Linux. The full pass needs the 4.6 MiB [template archive](../../data/gguf-templates.tar.xz), `prlimit`, a temporary filesystem that supports sparse files and several CPU hours. It reads no model weights. Use fresh output directories. Add `--resume` to the same grid command after an interruption with unchanged inputs.

```sh
tools/build-planner.sh
python3 tools/cache_study/context_grid.py --out .work/aligned-batch --tmp /dev/shm
python3 tools/cache_study/context_grid.py --out .work/aligned-chat --tmp /dev/shm --chat
python3 tools/cache_study/context_export.py --native .work/aligned-batch --chat .work/aligned-chat
```

The exporter checks the saved plans, probe receipts and all original batch readings. The [browser index](../../docs/context-length/plans.json) stores the first allocation and runs of equal differences between consecutive allocations. The export decodes them and checks every byte against the planner. Use `--write` on the last command to regenerate the Parquet and browser files in a working copy.

## Try real chat launches

The [18 launches](../../data/context-loaded.csv) used six full Q4_K_M files at 6,400 tokens. Each ran once with F16, Q8 keys and Q4 values, and the reverse. All 18 logs matched the single-output context and compute plans at the precision printed by llama-cli. We gave it a short prompt and a two-token output limit. The process peaks include any resident pages and other runtime allocations during those short runs.

This optional step downloads up to 2.41 GiB for six files. Use Linux x86-64 with AVX2, GNU time and the [b13638 Ubuntu CPU build](https://github.com/ggml-org/llama.cpp/releases/tag/b13638). Set `LLAMA_BIN` to the directory that holds `llama-cli` and its shared libraries. Build the native planner first.

```sh
PYTHONPATH=tools/cache_study python3 - <<'PY'
from inputs import BASE, STUDY, pairs, weight
(STUDY / "models").mkdir(parents=True, exist_ok=True)
for source, variants in pairs():
    weight(source, variants[BASE], download=True)
PY
python3 tools/cache_study/context_loaded.py --out .work/chat-runs --cli "$LLAMA_BIN/llama-cli"
python3 tools/cache_study/context_loaded.py --out .work/chat-runs --verify
```

Use a fresh output directory and keep it for verification. The program checks the runtime, buffer logs, model file digests and exit status. Your peak resident readings can differ.
