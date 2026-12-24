# GGUF Diff

[Compare two files in a browser](https://paul-cch.github.io/which-gguf/gguf-diff/) · [Get the offline HTML file](https://github.com/paul-cch/which-gguf/releases/download/gguf-diff-v1.1/gguf-diff.html) · [Download all 1,209,147 tensor records](https://github.com/paul-cch/which-gguf/releases/download/gguf-diff-v1.0/tensor_layouts.parquet)

Where do the extra bytes go when you move from Q4 to Q8? In Unsloth’s [Mistral Nano files](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/tree/230bd63684ec5070de38c6feecec8ce2767de429) the 90,194,313,216 routed expert weights use MXFP4 in both downloads. Exactly 394 other tensors move from Q8_0 to BF16. Those 4,951,375,872 values account for the entire 4,641,914,880-byte difference.

![Two NemoChonk Nano GGUFs with the same 47.92 GB MXFP4 allocation and a Q8_0 to BF16 change](../../docs/gguf-diff/preview.png)

## Four examples

We chose these examples to show different ways that file labels and sizes can hide storage changes. Each pair has identical names and shapes across the two tensor directories. A matching storage type tells us how many bytes the tensor takes. The values inside those bytes can differ.

| Unsloth build A → B | Tensors changing type | Values changing type | File size change |
| --- | ---: | ---: | ---: |
| [NemoChonk Nano · UD-Q4_K_XL → UD-Q8_K_XL](https://paul-cch.github.io/which-gguf/gguf-diff/#a=unsloth%2FNemoChonk-Nano-95B-A7B-Preview-GGUF%3AUD-Q4_K_XL&b=unsloth%2FNemoChonk-Nano-95B-A7B-Preview-GGUF%3AUD-Q8_K_XL) | 394 / 1,048 | 5.2% | +4.64 GB |
| [Muse Glimmer · UD-IQ4_XS → UD-Q4_K_XL](https://paul-cch.github.io/which-gguf/gguf-diff/#a=unsloth%2FMuse-Glimmer-1.5-30B-GGUF%3AUD-IQ4_XS&b=unsloth%2FMuse-Glimmer-1.5-30B-GGUF%3AUD-Q4_K_XL) | 221 / 731 | 23.6% | +7.51 MB |
| [Qwen4 · UD-Q4_K_XL → UD-Q5_K_XL](https://paul-cch.github.io/which-gguf/gguf-diff/#a=unsloth%2FQwen4-35B-A3B-GGUF%3AUD-Q4_K_XL&b=unsloth%2FQwen4-35B-A3B-GGUF%3AUD-Q5_K_XL) | 100 / 912 | 77.7% | +6.96 GB |
| [DeepSeek V4.1 Flash 1214 · UD-Q3_K_XL → UD-Q4_K_XL](https://paul-cch.github.io/which-gguf/gguf-diff/#a=unsloth%2FDeepSeek-V4.1-Flash-1214-GGUF%3AUD-Q3_K_XL&b=unsloth%2FDeepSeek-V4.1-Flash-1214-GGUF%3AUD-Q4_K_XL) | 123 / 1,043 | 17.8% | +15.64 GB |

On Glimmer, 369,714,176 bytes of increases and 362,192,896 bytes of decreases nearly cancel. The headers and padding shrink by 14,528 bytes. Even with a difference of just 7.51 MB, 6.58 billion values change format.

One Qwen4 tensor accounts for 3.84 GB of the 6.96 GB change. Search for `per_layer_token_embd.weight` in the directory. This is the [n-gram lookup table](../engram/README.md) in shard two. The input embedding in the first shard is a separate tensor called `token_embd.weight`.

### Which DeepSeek expert tensors use K quants?

We counted [the 1214 release](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/d84dcdef7b153330554f89c54070152486b12b8f) one tensor at a time. Each build has 120 routed expert tensors, with 384 matrices and 4,529,848,320 elements per tensor. The table excludes the shared experts, attention, the Engram lookup table and other tensors.

| GGUF label | IQ formats | Q3_K | MXFP4 |
| --- | ---: | ---: | ---: |
| [UD-Q2_K_XL](https://paul-cch.github.io/which-gguf/gguf-diff/#a=unsloth%2FDeepSeek-V4.1-Flash-1214-GGUF%3AUD-Q2_K_XL&b=unsloth%2FDeepSeek-V4.1-Flash-1214-GGUF%3AUD-Q3_K_XL&group=experts) | 113 | 0 | 7 |
| [UD-Q3_K_XL](https://paul-cch.github.io/which-gguf/gguf-diff/#a=unsloth%2FDeepSeek-V4.1-Flash-1214-GGUF%3AUD-Q3_K_XL&b=unsloth%2FDeepSeek-V4.1-Flash-1214-GGUF%3AUD-Q4_K_XL&group=experts) | 21 | 8 | 91 |
| [UD-Q4_K_XL](https://paul-cch.github.io/which-gguf/gguf-diff/#a=unsloth%2FDeepSeek-V4.1-Flash-1214-GGUF%3AUD-Q3_K_XL&b=unsloth%2FDeepSeek-V4.1-Flash-1214-GGUF%3AUD-Q4_K_XL&group=experts) | 0 | 0 | 120 |

In UD-Q3_K_XL, the gate and up tensors in blocks 0 and 39 use IQ3_XXS. All 120 routed tensors in UD-Q4_K_XL use MXFP4. [See the counts by projection](../../data/deepseek-expert-layouts.json).

### How much CPU time do these formats take?

We timed six active expert matrices on one AVX2 thread with synthetic inputs. IQ3_S and Q3_K both occupied 30,412,800 bytes. IQ3_S took 2.39 to 3.12 times as much process CPU time across two runs and two shapes. The model’s overall speed and output quality remain unmeasured.

[Compare nine formats](https://paul-cch.github.io/which-gguf/expert-cpu/) · [Methods and runner](expert-cpu.md) · [All 20,736 calls](../../data/expert_timings.parquet)

To check the results, run these commands from the repository root with PyArrow and Node.js installed. The last command builds the offline viewer in a new file.

```sh
python3 tools/gguf_diff/expert_export.py
node --test tests/expert-cpu.test.js
python3 tools/gguf_diff/expert_offline.py expert-cpu.html
```

[Exact totals, revisions and type changes](../../data/gguf-diff-examples.json) · [Independent calculation from Parquet](examples.py)

## How much of the second download do I already have?

[Compare DeepSeek UD-IQ1_S and UD-IQ1_M](https://paul-cch.github.io/which-gguf/gguf-diff/#a=unsloth%2FDeepSeek-V4.1-Flash-1214-GGUF%3AUD-IQ1_S&b=unsloth%2FDeepSeek-V4.1-Flash-1214-GGUF%3AUD-IQ1_M) and open **Already have A?**. The second download is 17.42 GB larger. The last part of each has a different name but the same SHA-256 digest. If you have the first set, 139.81 GB of the second consists of files you lack.

| Both five-part builds | Bytes |
| --- | ---: |
| A · UD-IQ1_S | 232,979,612,925 |
| B · UD-IQ1_M | 250,404,355,421 |
| Identical final file | 110,595,290,592 |
| Files unique to B | 139,809,064,829 |

We checked 21,961 pairs of builds within the same repository in the December 23 snapshot. Of those, 168 pairs share at least one complete file. This measure assumes you have all of A and compares full-file digests. Network transfers and disk use also depend on chunk reuse, cache behavior and whether you keep separate copies. The browser only offers this calculation for catalog entries. A local header does not prove a file’s contents.

The [Hugging Face CLI extension](https://github.com/paul-cch/hf-gguf#install) uses the same index. Run these commands to see shared files, then restrict the tensor counts to the routed experts. The first comparison fetches a 1.86 MB index.

```sh
hf extensions install paul-cch/hf-gguf
hf gguf diff unsloth/DeepSeek-V4.1-Flash-1214-GGUF:UD-IQ1_S UD-IQ1_M
hf gguf diff unsloth/DeepSeek-V4.1-Flash-1214-GGUF:UD-Q3_K_XL UD-Q4_K_XL --group experts --offline
```

For a comparison with another repository, give a full `OWNER/REPO:QUANT` for the second build too. The browser can reopen that exact pair. When comparing different models, tensor names may have different meanings. The percentage of values that change storage type only covers names whose shapes match.

## Use your own files

Select a catalog pair, or use the file buttons under A and B. For local models, select all numbered parts together. The browser reads up to 32 MiB at the start of the first file and 1 MiB from each later file. The offline HTML contains the catalog, reader and licenses. No local paths, names or text are sent to a server. Shared links work only for catalog pairs.

The online version can also open a public Hugging Face model or file link. It requests a repository listing and lets you choose which headers to read. It requests up to 20 MiB from the first file and 256 KiB from each later one, with a limit of 32 parts. This can include the entire file for a small input. It stops if the host ignores byte ranges. Some files have larger headers or use a newer GGUF format. Use a current browser with WebAssembly memory64 support and open only files you trust.

In the layer map, the upper strip shows file A and the lower strip shows file B. Use the arrow keys to step between numbered blocks. Open a row in the tensor directory for both shapes and zero-based byte offsets. The CSV includes all four dimensions in GGML order. A missing tensor leaves the corresponding columns blank. The CSV omits filenames and paths. Check the tensor names before sharing a comparison from a private file.

## How we matched the tensors

1. Start with the [23 December snapshot](../../docs/catalog.json) and the [weight-free archive](../../data/gguf-templates.tar.xz). The 2,185 builds span 115 model names. Some builds reuse files, giving 2,640 file references and 2,563 distinct file digests.
2. Read each directory with the [GGUF API](https://github.com/ggml-org/llama.cpp/blob/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098/ggml/include/gguf.h). The same [C++ reader](../tensors.cpp) runs natively and in the browser. Templates preserve tensor names, shapes, types and offsets within the payload. They shorten the original metadata. We restore each file offset using the original header length from the manifest.
3. For each file check the order, alignment, dimensions, quantization block size, stored bytes, padding and total length. Compare the result to the original [aggregate counts by storage type](../../data/tensor_types.parquet). During the build we also compared names, types, element counts, offsets and sizes with the saved original directories for all 2,563 files.
4. Match exact names across all parts. Compare the four dimensions returned by `gguf_get_tensor_ne`. This API pads missing dimensions with ones, so an explicit trailing one and an omitted dimension compare equal. Report missing names and changed shapes separately. Compute the share of values that change format among names with matching dimensions.
5. The size change is the sum of tensor byte changes plus the difference in headers and padding. MB and GB use powers of 1,000. The chart uses tensor storage only for bar widths and labels the total file sizes above and below. File sizes include all shards. The same number of bytes can encode different weights.

Routed expert matrices are weights with names matching `blk.N.ffn_{gate,up,down,gate_up}_exps.weight` for integer N. Shared matrices use `_shexp`. Attention groups use `blk.N.attn_`. The other named groups use exact matches for the input embedding, output weight and per-layer embedding. All remaining tensors stay in the totals.

## Reproduce

Use the [project build instructions](../../README.md#reproduce) for llama.cpp and the Python dependencies. Use Python 3.11 or later. No model weights are required. Run these commands from the repository root with a new scratch directory for the scan.

```sh
export WORKDIR="${WORKDIR:-$PWD/.work}"
tools/gguf_diff/build.sh --native
python3 tools/gguf_diff/scan.py --out "$WORKDIR/gguf-diff"
python3 tools/gguf_diff/export.py --dirs "$WORKDIR/gguf-diff"
python3 tools/gguf_diff/examples.py
node --test tests/gguf-diff.test.js
python3 tests/diff_view.py chromium firefox webkit
python3 tools/gguf_diff/offline.py "$WORKDIR/gguf-diff.html"
```

The view test needs Playwright and its browsers. It follows the links from the memory picker to the tensor directory, checks the DeepSeek expert counts and verifies which filters survive a reload.

If you have the original collector outputs, add `--original-dirs "$WORKDIR/tensor-directories"` to the scan. Use `--write --out NEW_FOLDER` with the exporter to create a fresh copy. Verification compares the decoded rows and the uncompressed index. The compressed bytes can depend on the library version.

The Parquet table has one row per tensor per build. Use `repo_id`, `revision` and `quant` to identify a build. Part numbers start at one. File offsets start at zero. Shared shards appear once for each build that uses them. [Snapshot counts and digests](../../data/tensor-layouts.json) include those repeated rows.

To rebuild the browser reader, first build [the browser planner](../build-browser.sh) with Emscripten 7.0.5. Run `tools/gguf_diff/build.sh` without `--native`. With Playwright and a browser installed, run the following command for a local replay. Set `--engine` to `chromium`, `firefox` or `webkit`. The test serves only the local templates and code through an intercepted browser route.

```sh
python3 tools/gguf_diff/check_web.py --out "$WORKDIR/diff-web.json" --engine chromium
```

[Chromium, Firefox and WebKit](../../data/gguf-diff-checks.json) each reproduced all 1,209,147 tensor records for 2,185 builds. The report lists the engine versions, asset digests and shared result digest.
