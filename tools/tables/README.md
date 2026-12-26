# Which GGUF? Data browser

[Try a 16 GiB laptop](https://paul-cch.github.io/which-gguf/data/#example=laptop) · [Check a 16 GiB Mac](https://paul-cch.github.io/which-gguf/data/#example=mac) · [Find a split between RAM and VRAM](https://paul-cch.github.io/which-gguf/data/#example=split) · [Latest data on Hugging Face](https://huggingface.co/datasets/paulccg/which-gguf/tree/main/data)

The 51 Parquet files in the 26 December 2026 snapshot total 17.82 MB. The 2,810,511 rows include CPU and Apple M3 memory plans, file hashes, individual tensor layouts and tests of model outputs. No model weights are required.

## Choose a download

- **[gguf-data.html](https://github.com/paul-cch/which-gguf/releases/download/coding-fit-v1.2.0/gguf-data.html)** contains the browser, all 51 files and the reader. Open the saved file in a recent browser with Web Workers and Web Crypto. It works offline.
- **[which-gguf-data.zip](https://github.com/paul-cch/which-gguf/releases/download/coding-fit-v1.2.0/which-gguf-data.zip)** contains the original Parquet files, SHA-256 checksums, a machine-readable manifest, a table guide and the SQL. Unzip it and work from the folder that contains `data/`.
- **[tables.csv](https://github.com/paul-cch/which-gguf/releases/download/coding-fit-v1.2.0/tables.csv)** is a short directory. Search this file if you only need one table.

You can check the downloads against [SHA256SUMS](https://github.com/paul-cch/which-gguf/releases/download/coding-fit-v1.2.0/SHA256SUMS). To check the files inside the ZIP, run `sha256sum -c SHA256SUMS` in the extracted folder on Linux or `shasum -a 256 -c SHA256SUMS` on macOS.

## Use the browser

1. Choose an example or search for a table by name, topic or column. The online reader fetches one selected file at a time from [the release tag](https://github.com/paul-cch/which-gguf/tree/coding-fit-v1.2.0/data). It checks the SHA-256 before decoding it locally. Links to Hugging Face open the current dataset, which can include later revisions.
2. Select a filter to edit it. Try `32K` for 32,768 tokens or `12 GiB` for 12,884,901,888 bytes. A plain number uses the column’s own unit. All filters must match. Text contains ignores case. Text equality is exact. Use **is null** for missing values.
3. Select a column heading to sort, reverse the order or return to file order. Nulls sort last. Ties use the original zero-based row number. Select that number to see or save a full record. **Columns** changes the display only.
4. **JSONL** saves up to 5,000 matching rows, including hidden fields, in the selected order. For larger results, **Page JSONL** saves the current page. **Parquet** always saves the whole original file. **DuckDB SQL** gives the query for every match.
5. **Copy link** includes the selected table, filters, order and page. The filter values appear in that link. Leave out private text. The offline browser shares a link to the public page.

## Query the files directly

Run `duckdb` from the extracted folder. The next query lists 64 Q4_K_M builds whose CPU plans fit a 16 GiB laptop with 3 GiB kept free. It assumes a 32K context and F16 keys and values.

```sql
SELECT model, quant, total_gib, repo_id, filename
FROM read_parquet('data/gguf.parquet')
WHERE quant = 'Q4_K_M' AND context_tokens = 32768
  AND kv_type = 'f16' AND total_bytes <= 13958643712
ORDER BY total_bytes DESC;
```

To use short table names, enter `.read views.sql` in the DuckDB CLI. The views last for the current session. Quote `"default"` when referring to the CPU table. This second example counts distinct builds across 1,440 qualifying plans. A build may fit with several expert cache sizes.

```sql
SELECT count(*) AS plans, count(DISTINCT (repo_id, revision, quant)) AS builds
FROM moe_plans
WHERE context_tokens = 32768 AND kv = 'f16'
  AND device_bytes <= 7516192768 AND host_bytes <= 21474836480;
```

To reproduce the [mixed-cache example](https://paul-cch.github.io/which-gguf/data/#example=keys), keep the Qwen2.5 0.5B Q3_K_M weights fixed. Both caches use 9.75 MiB. Moving Q8 from keys to values changed 510 answers. The model gained 221 correct answers and lost 289.

```sql
SELECT q4k_q8v_vs_q8k_q4v AS change, count(*) AS questions
FROM kv_choices_mixed
WHERE file_id = 'mixed-qwen25-05-q3'
  AND q4k_q8v_vs_q8k_q4v <> 'same'
GROUP BY 1
ORDER BY 1;
```

Compare [the same Nanbeige file before and after moving KV to RAM](https://paul-cch.github.io/which-gguf/data/#example=kvram). At 32K with an F16 cache, the software Vulkan plan goes from 8.65 to 3.26 GiB of VRAM and from 1.09 to 6.59 GiB of RAM. Keep the requested layers and `cpu_moe` fixed. The CPU also handles attention when `no_kv_offload` is true.

```sql
SELECT no_kv_offload, round(gpu_bytes / 1073741824, 2) AS vram_gib,
       round(host_bytes / 1073741824, 2) AS ram_gib
FROM coding_offload
WHERE repo_id = 'Nanbeige/Nanbeige4.3-3B-GGUF' AND quant = 'Q8_0'
  AND context = 32768 AND kv = 'f16' AND gpu_layers = 'all' AND NOT cpu_moe
ORDER BY no_kv_offload;
```

`queries.sql` reproduces the eight browser examples. To save more than 5,000 rows as a new file, wrap the copied query in DuckDB’s `COPY` command. Remove its final semicolon inside the parentheses.

```sql
COPY (
  SELECT * FROM read_parquet('data/tensor_layouts.parquet')
  WHERE storage_type = 'Q4_K'
) TO 'q4-tensors.parquet' (FORMAT PARQUET);
```

The browser builds the SQL from named columns, supported comparisons and escaped values. It never executes SQL. The online query uses the same pinned GitHub file. DuckDB may download its `httpfs` extension on first use. Check **Use the files in the ZIP** for an offline query.

## What the rows mean

See [the dataset card for this release](https://github.com/paul-cch/which-gguf/blob/coding-fit-v1.2.0/hub/dataset.md) for collection methods, units, matching keys and limits. The manifest lists the actual totals for this snapshot. Each table counts a different thing, such as a tensor, a prompt or a memory plan. The same builds and test questions appear more than once.

- The [cache tests](https://paul-cch.github.io/which-gguf/kv-choices/) reuse 1,267 questions. Select one weight file before counting changes. Many rows have unknown correctness because the model chose the same answer each time. Use the [scores for every file](https://paul-cch.github.io/which-gguf/kv-choices/summary.csv) for accuracy.
- CPU, Apple M3 and software Vulkan results estimate allocations. Leave room for other applications. A plan alone cannot predict throughput, maximum process memory or whether a model answers correctly.
- [Reused tables](https://paul-cch.github.io/which-gguf/data/#example=reuse) assume you already have the matching source file. Check the target’s other parts before skipping a download.
- [Puli recall](https://paul-cch.github.io/which-gguf/data/#example=recall) covers one synthetic lookup at each length on one A100. [Tool call replay](https://paul-cch.github.io/which-gguf/data/#example=dory) tests rendering and parsing. The Dory replay did not use model generation.

Powered by Loyal Puli 1.5 by [Loyal](https://loyal.ai).

Original measurements and the compiled index are [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). Each model retains its own terms. Code is MIT licensed. The offline browser includes the license texts for Hyparquet, fzstd, Inter and IBM Plex Mono.

## Rebuild from source

Use the [coding-fit-v1.2.0 tag](https://github.com/paul-cch/which-gguf/tree/coding-fit-v1.2.0) with Node 22 or later, Python 3.10 or later and the versions in [tools/requirements.txt](https://github.com/paul-cch/which-gguf/blob/coding-fit-v1.2.0/tools/requirements.txt). From the repository root run

```sh
npm ci --prefix tools/tables --ignore-scripts
npm run --prefix tools/tables build
python3 -I tools/tables/catalog.py --check
node --test tests/data.test.js
node tools/tables/test-reader.mjs
python3 -I tools/tables/bundle.py output
```

The reader uses Hyparquet and fzstd in a worker. It keeps matching row positions, reads the requested columns for filtering and materializes each page in file order before applying the selected display order. It only opens the listed snapshot files. The packaged HTML blocks network requests and includes every Parquet file as base64.
