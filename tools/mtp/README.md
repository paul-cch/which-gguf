# Does my GGUF include multi-token prediction?

[Check a build](https://paul-cch.github.io/which-gguf/mtp/) · [Inspect a local file](https://paul-cch.github.io/which-gguf/inspect.html) · [Test speed on a Linux CPU](benchmark.md) · [Download the data](https://huggingface.co/datasets/paulccg/which-gguf)

The answer can change within one release. In [ggml-org’s Qwen3.5 0.8B](https://huggingface.co/ggml-org/Qwen3.5-0.8B-GGUF), Q8_0 and BF16 include a multi-token prediction (MTP) block. Q4_0 leaves it out. A draft can also come as a separate GGUF. Use the same repository and revision for both files.

| Main file | What to use with llama-server | Additional CPU buffers |
| --- | --- | ---: |
| ggml-org Qwen3.5 0.8B Q8_0 | Built in | 85.8 MiB |
| ggml-org Gemma 4 E2B Q4_0 | Separate Q4_0 assistant | 41.6 MiB |
| Unsloth Qwen4 35B UD-Q4_K_M | Built in | 651.4 MiB |
| ggml-org Qwen4 35B Q4_K_M | Separate Q4_0 draft | 1,111.4 MiB |

Each row compares the same main file with drafting on and off at 32K context, F16 KV and at most two draft tokens. The two Qwen4 rows use different weights. The smaller overhead alone cannot tell you which model uses less memory overall or which one generates faster.

## Look up a build

If you already have a separate draft, paste its name, full SHA-256 or pinned Hugging Face link into the [search box](https://paul-cch.github.io/which-gguf/mtp/#lookup). For example, the [Q8_0 Gemma 4 E2B draft](https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF/blob/2a8538c2e2d4687953a86c422c7c623cfd022880/mtp-gemma-4-E2B-it-Q8_0.gguf) pairs with three main builds in that revision. Some publishers give identical drafts more than one name. The command uses one path per checksum.

The [inventory](../../data/mtp-builds.csv) has one row per main build. A split download counts as one build. The [draft table](../../data/mtp-drafts.csv) groups identical files by SHA-256 within a repository. The [CPU plans](../../data/mtp-plans.csv.gz) contain the sizes in bytes for 84,720 combinations, including drafting off. The equivalent Parquet tables are `mtp_builds`, `mtp_drafts` and `mtp_plans`.

```sh
python3 which_gguf.py ggml-org/gemma-4-E2B-it-GGUF --check --quant Q4_0 \
    --mtp --draft-max 2 --all -c 32K -m 8 --json
```

Use `--draft-file` with an exact draft path or SHA-256 to select one. A built-in block needs `--spec-type draft-mtp` but no second model. For a separate file the generated command also uses `-md`. The output includes the repository revision, files, RAM overhead and the longest tested context that fits.

## What we checked

1. **Built in.** [The scanner](directory.h) checks every part of each build. It reads the architecture, block count and NextN layer count, then looks for tensors in the declared prediction block. It requires the main layers, a projection and normalization tensors for both inputs. In this snapshot 169 of 2,185 builds met those conditions. A local file with a declaration but no block gets a separate warning.
2. **Separate draft.** For other builds we looked for `mtp-*.gguf` in the same pinned revision, including subfolders. Of 77 distinct drafts, 74 passed the planner. For each one, the original headers and the weight-free templates gave identical plans at 2K with drafting off or limited to two tokens, across all three cache types. llama.cpp b13638 rejected the three Qwen3.8 Flash Next files labelled `shared` because `token_embd.weight` was missing. They remain in the draft table with the reason and never appear in commands.
3. **Pairing.** [The paired planner](paired.cpp) checks the vocabulary size, NextN width and draft layers, then asks llama.cpp to build the graphs. There are 557 pairings for 199 additional main builds. A graph that fits does not establish that the tokenizer or weights are correct. A missing match leaves open other revisions, dedicated draft repositories and other speculative decoding methods.
4. **Full files.** [The verification record](../../data/mtp-checks.json) identifies the files and runtime. All 120 plans each for Qwen3.5 0.8B Q8_0 and the two-part Qwen4 35B UD-Q4_K_M, plus 105 plans for Gemma 4 E2B Q4_0 and its Q4_0 assistant, matched the full files. The server generated 32 tokens in each of three settings per model for Qwen3.5 and Gemma 4 E2B. Within each model the three runs gave identical token IDs. We checked the server’s allocation logs against the plans, including the Gemma assistant’s rotation buffers with Q8 cache. A counting prompt tells us little about general performance.
5. **Browser.** The offline inspector reads a dropped file’s header and tensor directory. Replaying all 2,185 sizing templates checks the classification and the original 46,032 text plans. The browser uses a saved table for server plans with MTP. It does not activate a prediction block in the WebAssembly model.

## Gemma 4 memory correction

Version 1.5.0 used the [C API default](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/src/llama-context.cpp#L4939) for sliding-window layers. It reserved the whole context. Version 1.5.1 uses [llama-server’s default](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/common/common.h#L610). If you pass `--swa-full`, the corrected table will underestimate your memory use.

At 128K with an F16 cache and a draft limit of two, [Gemma 4 E2B Q4_0 with its Q4_0 assistant](https://paul-cch.github.io/which-gguf/mtp/#repo=ggml-org/gemma-4-E2B-it-GGUF&quant=Q4_0&ctx=131072) needs 3.48 GiB of planned CPU buffers. The old table showed 5.00 GiB.

The change affects 51,000 plans across 155 Gemma 4 builds. We checked the context allocation of every baseline against the all-text picker. Independently, the stock `llama-fit-params` tool gave these context sizes from the sizing templates with drafting off. Its compute column uses different output limits.

| Main file | Context | Cache | Default window | With `--swa-full` |
| --- | ---: | --- | ---: | ---: |
| ggml-org Gemma 4 E2B Q4_0 | 8K | Q8_0 | 36 MiB | 82 MiB |
| ggml-org Gemma 4 E2B Q4_0 | 32K | F16 | 201 MiB | 576 MiB |
| Unsloth Gemma 4 31B UD-IQ2_XXS | 256K | F16 | 21,480 MiB | 225,280 MiB |

To check the last row locally, set `model` to the first model file and run the command again with `--swa-full`. The Host columns give model, context and compute allocations in whole MiB, rounded down.

```sh
llama-fit-params --offline --fit-print on -dev none -ngl 0 -m "$model" \
    -c 262144 -ctk f16 -ctv f16 -fa on -b 512 -ub 128 -t 4 --no-repack
```

## How to interpret a plan

We used [llama-server b13638](https://github.com/ggml-org/llama.cpp/releases/tag/b13638) with one CPU slot, four threads, batch 512, microbatch 128, Flash Attention on and repacking off. Context lengths double from 2K to 256K, capped at the main file’s training context. K and V use the same format, F16, Q8_0 or Q4_0. The draft uses F16 where it has its own KV cache. The maximum number of draft tokens is 0, 1, 2, 4 or 8. Zero is the baseline. Each separate pairing includes its own copy of that baseline.

[The context builder](contexts.h) requests one target output plus the draft limit, one draft output and the server’s rollback allowance. Some models need recurrent state. Gemma 4 shares the target KV cache and can allocate rotation buffers with compressed KV. The CPU contexts share compute space. Count the larger reservation once. For an embedded block the active model allocation already includes the additional weights.

```text
total = model_bytes + draft_model_bytes
      + target_context_bytes + draft_context_bytes
      + target_compute_bytes + draft_compute_bytes - shared_compute_bytes
overhead = total - total_with_drafting_off
```

Compare the two server settings in the same row. The main picker uses a different CPU configuration. For 39 of the 368 builds with MTP plans, its weight allocation includes an extra 216 to 756 MiB for repacking. For example, the UD-Q2_K_XL file of [Gemma 4 12B](https://paul-cch.github.io/which-gguf/mtp/#repo=unsloth/gemma-4-12b-it-GGUF&quant=UD-Q2_K_XL) changes by 540 MiB before turning drafting on. The server commands here use `--no-repack`.

Keep extra RAM available for the runtime, file mappings, other processes and the OS. Different backends and builds can change these allocations. These tables cover text-only CPU inference. For a separate comparison of vocabulary sharing, see [Loyal 6GB](../loyal/mtp/).

## Reproduce one result without downloading the model

Use Linux with a filesystem that supports sparse files, Python 3.11 or later and a C++17 compiler. Run from the repository root. Start with [the pinned CPU build](../../README.md#reproduce). The release used the [b13638 Linux x86-64 libraries and Haswell backend](../vision/README.md#exact-build-used-for-the-published-file) with the pinned source headers. Set the library variables from that section before building the MTP tools to use the same binaries.

```sh
export WORKDIR="$PWD/.work"
python3 -m pip install -r tools/requirements.txt
tools/build-planner.sh
tools/mtp/build.sh
python3 tools/mtp/replay.py ggml-org/gemma-4-E2B-it-GGUF Q4_0
python3 tools/mtp/replay.py unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_M
```

After setup the replay uses the checked-in [main model archive](../../data/gguf-templates.tar.xz) and [draft archive](../../data/mtp-templates.tar.xz). The 77 drafts share 62 distinct sizing templates. Each preserves tensor geometry and the metadata needed to construct the graph. The temporary GGUFs have sparse payloads and contain no usable weights. `--all` compares the entire snapshot with the released CSV. Use a fresh private work directory for each build of llama.cpp.

## Rebuild from source metadata

The main model snapshot comes from [the regular collection](../../README.md#reproduce). To rebuild the MTP tables from that snapshot, the following commands fetch public repository metadata and bounded prefixes of matching drafts and control files. They cache the original headers locally. HTTP range requests can include some weight bytes. Review the publishers’ terms before fetching any files.

```sh
python3 tools/mtp/snapshot.py
python3 tools/mtp/measure.py
python3 tools/mtp/sidecars.py
python3 tools/mtp/pairs.py
python3 tools/mtp/replay.py --pack
python3 tools/mtp/export.py
```

For the optional browser comparison, build the [offline pages](../offline.py), install Playwright with Chromium, then run `python3 tools/mtp/check_web.py`. Use the same engine for the offline page and the files under `docs`.

To check real weights, obtain the exact files in [the verification record](../../data/mtp-checks.json). Assign `tiny` to Qwen3.5 Q8_0, `qwen_a` and `qwen_b` to the two Qwen4 parts in order, and `gemma` and `assistant` to the Gemma Q4_0 pair. Keep the original shard names and run one command at a time.

```sh
d="$WORKDIR/spec"
"$d/measure" "$tiny" > "$d/tiny-plans.csv"
"$d/measure" "$qwen_a" "$qwen_b" > "$d/qwen4-actual.csv"
"$d/paired" "$gemma" "$assistant" > "$d/gemma-actual.csv"
python3 tools/mtp/smoke.py "$LLAMA_LIB_DIR/llama-server" "$tiny" > "$d/smoke.json"
python3 tools/mtp/smoke.py "$LLAMA_LIB_DIR/llama-server" "$gemma" --draft "$assistant" > "$d/gemma-smoke.json"
python3 tools/mtp/verify.py
```

[Run the balanced CPU benchmark](benchmark.md) to compare speed with and without drafting on your own machine.
