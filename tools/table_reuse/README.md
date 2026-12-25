# Can I keep the big GGUF when I change quantization?

Yes, if the table inside it matches. For [Unsloth DeepSeek Flash 1214](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/d84dcdef7b153330554f89c54070152486b12b8f), part 6 of `UD-IQ2_XXS` and part 7 of `UD-Q2_K_XL` hold the same Q5_K table. Keep part 6 where it is. Download the first six parts of `UD-Q2_K_XL` and give llama.cpp the original table with `--ple`. That leaves **199.62 GB to download out of 334.79 GB**.

[Check your own builds](https://paul-cch.github.io/which-gguf/reuse/) · [Offline browser and Python downloads](https://github.com/paul-cch/which-gguf/releases/tag/gguf-reuse-v1.0.0) · [File list](../../docs/reuse/tables.csv) · [All matches](../../docs/reuse/switches.csv)

| Already have | Want | Can skip |
| --- | --- | ---: |
| DeepSeek 1214 · Unsloth UD-IQ2_XXS, part 6 | [Unsloth UD-Q2_K_XL](https://paul-cch.github.io/which-gguf/reuse/) | 135.17 GB |
| DeepSeek 1214 · Unsloth UD-IQ1_S, part 5 | [ISTA-DASLab GSQ-RCO-IQ2_XXS](https://paul-cch.github.io/which-gguf/reuse/#from=deepseek/unsloth/UD-IQ1_S&to=deepseek/ISTA-DASLab/GSQ-RCO-IQ2_XXS) | 110.60 GB |
| Qwen4 35B A3B · Unsloth BF16, part 3 | [ISTA-DASLab GSQ-RCO-IQ3_XXS with BF16](https://paul-cch.github.io/which-gguf/reuse/#from=qwen4/unsloth/BF16&to=qwen4/ISTA-DASLab/GSQ-RCO-IQ3_XXS-BF16) | 40.96 GB |
| Qwen4 35B A3B · Unsloth UD-IQ2_XXS, part 2 | [AtomicChat AD-Q4-Quality](https://paul-cch.github.io/which-gguf/reuse/#from=qwen4/unsloth/UD-IQ2_XXS&to=qwen4/AtomicChat/AD-Q4-Quality) | 0 GB |

In the last row, both files are 11.52 GB and both use IQ4_NL. Their tensor bytes differ. In the first row the whole-file SHA-256 values differ too, but only the headers changed. A file name, size or quantization label can't tell these cases apart.

## Check a file on your computer

Open [gguf-reuse.html](https://github.com/paul-cch/which-gguf/releases/download/gguf-reuse-v1.0.0/gguf-reuse.html) in a browser or download [gguf-reuse.pyz](https://github.com/paul-cch/which-gguf/releases/download/gguf-reuse-v1.0.0/gguf-reuse.pyz) and run it with Python 3.10 or later. Both work offline. The Python tool uses the standard library. The [checksums](https://github.com/paul-cch/which-gguf/releases/download/gguf-reuse-v1.0.0/SHA256SUMS) cover the two tools and both CSV files.

```sh
python3 -I gguf-reuse.pyz --list
python3 -I gguf-reuse.pyz --file ./my-table.gguf
python3 -I gguf-reuse.pyz --file ./my-table.gguf --prove --json
```

Choose the single part containing the table. The name can differ. The checker reads the whole file in 4 MiB blocks, checks the header and SHA-256, then lists builds in order of bytes left to fetch. A large file can take several minutes. Use `--sha256` with a 64-digit file hash for an index lookup without reading a file.

With `--prove`, the checker starts a SHA-256 calculation for each candidate header and feeds each one the same tensor bytes. It adds any trailing zero padding for that variant and checks the result against the complete file hash in the Hub index. A failure stops the command. The `reproduced_sha256` list in the JSON includes the original. This takes more CPU time and needs no second copy on disk.

To preview a switch by name, run the following.

```sh
python3 -I gguf-reuse.pyz --from deepseek/unsloth/UD-IQ2_XXS \
  --to deepseek/unsloth/UD-Q2_K_XL --dry-run
```

This prints an [`hf download --dry-run` command](https://huggingface.co/docs/huggingface_hub/guides/cli) for the remaining parts. With `--to` and no `--dry-run`, it prints a shell command that checks your local table before fetching any weights. **Review the command and set the table path first.** Run it in a fresh directory on Linux or macOS with `sha256sum` or `shasum`, `hf` and `llama-fit-params` on your path. Avoid commas in the table path. Keep the table in place and pass the same `-m` and `--ple` arguments to `llama-cli` when ready.

GB counts a billion bytes. The download total includes all other parts, before any savings from files you already have in cache. Allow space for temporary files. Reusing the table saves storage and bandwidth. The target model still needs the table at runtime.

## How we checked the tables

Our 24–25 December 2026 snapshot covers **87 paths** from seven publishers across 12 repositories. We counted 70 numbered parts and 17 separately named tables. Some of the latter still carry split numbers inside the GGUF. The 87 paths point to 44 distinct files containing 17 distinct versions of `per_layer_token_embd.weight`. The [catalog](../../docs/reuse/catalog.js) pins every revision, file size and SHA-256.

1. We parsed the GGUF headers and required one tensor with the expected name, dimensions and type. We separated the payload from the header and any trailing padding. Qwen4 uses a width of 128 and 160,003,584 rows. DeepSeek uses 256 and 768,022,850 rows.
2. We grouped distinct files by tensor format and shape. This left 81 unordered pairs. For 48 the tensor data matched. The other 33 differed in the first 32 KiB of tensor data. A matching prefix alone never qualified a pair.
3. For 18 comparisons we used the Hub's [Xet file reconstruction API](https://huggingface.co/docs/xet/api). We aligned segments by their offset within the tensor. We counted a shared segment only when its byte range, storage object ID and chunk indices agreed. We read and compared every remaining range. Together the aligned segments and gaps cover each tensor exactly once.
4. Files can use different storage segments for the same bytes. In five more groups, we requested `/v2/file-chunk-hashes` with `X-Range-Dirty` covering the header and the first 2 MiB of the payload. We compared the complete prefix up to the returned chunk boundary. We required matching payload offsets, remaining lengths, chunk counts and identical `hashRanges[1]` for the rest. The request end is inclusive and the response end is exclusive. We recorded the SHA-256 of that JSON value after sorting its keys and removing whitespace between entries.
5. The [coverage records](../../data/gguf-table-proof.json) connect files that match. They include actual headers, compared ranges, suffix summaries and negative examples. Equalities based on Hub storage metadata depend on the Hub. Run `--prove` on one local copy to check the published file digests independently of the storage layout.

We also streamed an entire [QUASAR-QAT IQ4_NL file](https://huggingface.co/QUASAR-QAT/Qwen4-35B-A3B-GGUF/blob/894b53b57d89dbef6e6c16cd0c89986009a5aa9b/ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf_file) through the checker. That one read covered 11,520,261,056 bytes and reproduced all four whole-file hashes for its tensor across QUASAR-QAT, Unsloth and AtomicChat. The process peaked at 49,468 KiB. We did not stream all 44 files in full.

**Keep 1017 and 1214 separate.** Nine older DeepSeek IQ4_NL, Q5_K and Q6_K files from Unsloth and ISTA-DASLab already differed from their 1214 counterparts in the first 32 KiB. Two Magnitude 1214 IQ4_NL files matched each other but differed from Unsloth's. Each had a 4,096-byte header and 2,784 bytes of trailing zeros.

## What llama.cpp accepted

We compared [llama.cpp b13638](https://github.com/ggml-org/llama.cpp/releases/tag/b13638) CPU plans for **1,054 switches**. 953 were Qwen4 and 101 were DeepSeek. Of the 1,054, 620 crossed publishers and 651 involved different whole-file hashes. Those categories overlap. Switching in the other direction counts separately because the other parts and bytes to fetch change.

For each target we made sparse files with the original headers and lengths. We ran the original layout, removed its table, supplied the existing file with [`--ple`](https://github.com/ggml-org/llama.cpp/blob/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098/src/llama-model-loader.cpp#L648-L711) and ran the planner again. For a build with a separate table, the original run passed that table explicitly. The files contained no usable model weights. All 1,054 substitutions matched the original host model, context and compute columns in whole MiB in each of two runs, one per repacking mode.

```sh
llama-fit-params -m ./first.gguf --ple ./existing-table.gguf \
  --offline --fit-print on --fit off --no-repack -ngl 0 -fa on \
  -c 32768 -ctk f16 -ctv f16 -b 512 -ub 128 -t 2 -tb 2
```

Use the `--no-repack` columns for the displayed plan. With repacking on, the printed host line can omit extra repacking buffers. These are allocation estimates at 32K with an F16 cache. We did not measure peak RAM, GPU placement, generation speed or answer quality across the switches.

Three target layouts failed on this CPU build. Magnitude Qwen4 NVFP4 failed on `output_hc_norm.weight` and Magnitude DeepSeek IQ2_XXS and IQ3_XXS failed on `output_norm.weight`. We offer no command for those targets. Of 89 listed destinations, 85 passed and have a matching source other than themselves. Of the 87 sources, 80 have at least one match.

## Recheck the release

From the repository root, the first two commands use only local data. The optional Hub check uses `huggingface_hub` (tested with 2.8.0) to compare public metadata for all 306 paths across 14 pinned revisions, including the nine older files. It fetches no weights. The export check uses [PyArrow](../requirements.txt).

```sh
python3 -m unittest discover -s tests -p test_gguf_reuse.py
node --test tests/table-reuse.test.js
python3 tools/table_reuse/check_hub.py
python3 tools/table_reuse/export.py
python3 tools/table_reuse/build.py ./new-output-directory
```

The [planner readings](../../data/gguf-table-measurements.json) and catalog reproduce [gguf_tables](../../data/gguf_tables.parquet) and [gguf_switches](../../data/gguf_switches.parquet) with `export.py --write`. The switches CSV omits the long checksums and memory columns. The [Hugging Face dataset](https://huggingface.co/datasets/paulccg/which-gguf) includes the full columns. The release contains no model weights. Check each publisher's model license before downloading.
