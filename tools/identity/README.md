# Identify a GGUF or an Ollama model

[Open GGUF ID](https://huggingface.co/spaces/paulccg/ollama-gguf-finder) and drop in a file, even if you renamed it. For a split download, select all the parts you have. The browser reads each file in 1 MiB chunks, checks its length and SHA-256, then shows the publisher, revision and any missing parts. You can also check an unlisted file against a full SHA-256 you trust.

**Offline** · Save [gguf-id.html](https://github.com/paul-cch/which-gguf/releases/download/gguf-id-v1.1/gguf-id.html) and open it directly, or download [gguf-id.pyz](https://github.com/paul-cch/which-gguf/releases/download/gguf-id-v1.1/gguf-id.pyz) for Python 3.9 or later. Both include the index. Neither calls a server, loads the weights for inference or needs a Hugging Face token.

```sh
python3 -I gguf-id.pyz --lookup ac6da0dfba84
python3 -I gguf-id.pyz --lookup qwen3-embedding:0.6b --json
python3 -I gguf-id.pyz ./renamed.blob
python3 -I gguf-id.pyz --expect 06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439 ./Qwen3-Embedding-0.6B-Q8_0.gguf
```

An ID from `ollama list` identifies a manifest. Its model, projector and draft layers have separate digests. In this example the model layer matches [Qwen’s 639,150,592-byte file](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF/blob/370f27d7550e0def9b39c1f16d3fbaa13aa67728/Qwen3-Embedding-0.6B-Q8_0.gguf). Templates and settings can still differ. Run `ollama show --modelfile qwen3-embedding:0.6b` to find the blob path on your machine.

A lookup checks the snapshot only. A 12-character prefix can suggest several matches. To verify the file itself, give the tool a path. A match says nothing about authorship, safety or permission to redistribute. An absent result might mean the index lacks that version.

The CLI exits with 0 for a lookup hit, a match for every file checked, or a match against `--expect`. With `--target`, 0 means at least one reusable part. With `--alternatives`, 0 means at least one other complete set shares a file. Exit 1 means the requested check did not match. Exit 2 indicates a usage or read error. JSON output can include local filenames and, in reuse mode, absolute paths.

## Keep the parts that match

**DeepSeek V4.1 Flash 1214 on stock llama.cpp.** If you have Q8_0, keep it. UD-Q8_K_XL changes just part 8 to an MXFP8 table that stock llama.cpp can’t read correctly. If you have UD-Q8_K_XL, [Unsloth explains how to load a Q8_0 or BF16 table with `--ple`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/blob/d84dcdef7b153330554f89c54070152486b12b8f/engram/README.md#mxfp8-note).

### Find matching sets offline

The [same 11.52 GB file](https://paul-cch.github.io/which-gguf/identify/#reuse?repo=nokeepai%2FQwen4-35B-A3B-Unbound-GGUF%4079bb72667c8003422afb3da0b9c465a890a9ad2a&have=IQ2_M-Paired%2FQwen4-35B-A3B-Unbound-IQ2_M-Paired-00001-of-00002.gguf&want=UD-Q4_K_M%2FQwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf&target=unsloth%2FQwen4-35B-A3B-GGUF%403260a77d6f04ad2a5b227b1915b6a1d148140fad) appears in two different Qwen4 repositories. If you have Nokeep’s IQ2_M-Paired and want Unsloth’s UD-Q4_K_M, part 2 matches. Check the SHA-256 of your copy before reusing it. Part 1 still costs 23.66 GB. In [this small example](https://paul-cch.github.io/which-gguf/identify/#reuse?repo=ggml-org-dev%2Fstories15M%407ab42450e893fb3e3e2831676418ebf062aa5be6&have=split%2Fstories15M-q8_0-00001-of-00003.gguf&want=tinyllamas%2Fsplit%2Fstories15M-q8_0-00001-of-00003.gguf&target=ggml-org%2Fmodels-moved%40499bc8821c6b12b4e53c5bffcb21ec206f212d81), all three files of a 26.7 MB stories15M download match under different paths.

Choose **Current repository** and **Current download**. The list under **Downloads with matching parts** puts the smallest remaining downloads first. For a specific comparison, set the target repository and file yourself. Both revision links point to the exact snapshots used in the comparison.

The Python tool reads the included index. Give it the pinned first part of the set you have. It prints each matching target URL and the number of bytes still needed. Add `--json` to get each target’s matching part numbers and missing paths. No files are read from the URL.

```sh
current='https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/blob/79bb72667c8003422afb3da0b9c465a890a9ad2a/IQ2_M-Paired/Qwen4-35B-A3B-Unbound-IQ2_M-Paired-00001-of-00002.gguf'
python3 -I gguf-id.pyz --alternatives "$current"
```

This example gives 127 other downloads, 119 of them in other repositories. They share files with the current set. They can differ in training, behavior, licensing and prompt format. Check the target model card before choosing one.

### Verify local files

The metadata comparison assumes you have all the current parts. The command below checks the actual bytes you have, even if your set is incomplete.

In [this Qwen4 comparison](https://paul-cch.github.io/which-gguf/identify/#reuse), changing from `UD-IQ2_XXS` to `UD-Q4_K_M` leaves the second part unchanged. Its published length and digest match at 130 paths across 18 repositories. Check your own copies against the pinned target first.

```sh
target='https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
python3 -I gguf-id.pyz --target "$target" ./current/*.gguf
```

The URL identifies the first part in the bundled snapshot. The tool skips files of the wrong length, reads all bytes of each remaining candidate and reports exactly which paths you need. The command above only reads files.

If the matches look right, you can create symbolic links on Linux or macOS. Choose a **new folder** in a directory you control.

```sh
python3 -I gguf-id.pyz --target "$target" --link-into ./switched ./current/*.gguf
```

Only verified matches get links. The tool refuses an existing destination. It prints an `hf download` command for the missing files, which you can review and run separately. Keep the originals in place and treat them as read-only. Changing a file through a link changes its source. Removing the source breaks the link.

## What the tables measure

The 23 December 2026 snapshot covers 23,926 paths from 1,124 Hub repositories and 216 Ollama tags. It includes all 2,640 paths in the memory picker.

1. [gguf_files](https://huggingface.co/datasets/paulccg/which-gguf/viewer/gguf_files/train) combines the first 1,000 public ungated GGUF results by downloads, the first 250 by trending score and the picker’s pinned revisions. We requested 1,133 distinct revisions. Nine yielded no eligible files. Three paths lacked usable metadata. We kept entries with a safe GGUF path, matching file and LFS lengths and a complete LFS SHA-256.
2. [ollama_layers](https://huggingface.co/datasets/paulccg/which-gguf/viewer/ollama_layers/train) uses the first 40 families on the [Ollama library page](https://ollama.com/library). We read up to 24 matching tags per family, including `latest` and selected size and quantization labels. The 216 tags resolve to 162 distinct manifests. Eleven of 190 distinct model, draft or projector layers also appear in the Hub sample. Join on `sha256` and `file_bytes`. Tags can move.
3. [gguf_reuse](https://huggingface.co/datasets/paulccg/which-gguf/viewer/gguf_reuse/train) compares unordered pairs of complete numbered sets within one repository revision. Of 1,568 sets, 72 lacked at least one numbered path. A publisher may store a common part separately. We excluded those sets from the comparison. Of 10,657 pairs, 1,195 share at least one whole file. For a switch from A to B, `need_b_from_a` is `bytes_b - shared_bytes`.
4. [gguf_cross_reuse](../../data/gguf_cross_reuse.parquet) lists only matches between different repositories. The 1,496 complete sets in 223 repositories give 1,107,603 unordered pairs across repositories. Of these, 9,193 share at least one file, 57 share more than one and nine share all their files. Each row gives both first-part paths, pinned revisions, the common SHA-256 values and the remaining bytes in either direction. A missing row means zero shared files only if both sets qualified for the comparison.

One 11,520,258,240-byte file has the same SHA-256 at 130 paths across 18 repositories. Of these, 128 paths belong to complete sets across 16 repositories. We checked the recorded sizes and digests against [1,882 Hub paths at 70 pinned revisions](../../data/reuse-cross-checks.json), covering all repositories in the pairs and both extra sources for this file.

These are published metadata matches. The indexer never fetched model weights. Network traffic can differ because download clients may reuse smaller chunks. Matching one part cannot establish that the others are compatible. Follow the target’s exact filenames and revision.

## Rebuild and check

Run from the repository root. The release used Python 3.12, Requests 2.34.2, PyArrow 27.0.0 and Node.js 24. Rebuild the offline clients from the committed snapshot without contacting either catalog.

```sh
python3 tools/identity/build.py dist/identity
python3 tools/identity/test_identity.py
python3 tools/identity/cross.py
python3 tools/identity/verify.py
```

The last command checks the two clients against every indexed path, layer and pair in both directions. The [release](https://github.com/paul-cch/which-gguf/releases/tag/gguf-id-v1.1) includes the four Parquet files and `SHA256SUMS`.

To collect a **new** selection on Linux or macOS, use a fresh working directory. The ranked lists and registry manifests change. An interrupted `fetch` reuses saved records.

```sh
work=$(mktemp -d)
python3 tools/identity/snapshot.py "$work" select
python3 tools/identity/snapshot.py "$work" fetch
python3 tools/identity/ollama_tags.py "$work" select
python3 tools/identity/ollama_tags.py "$work" fetch
python3 tools/identity/catalog.py "$work" "$work/export"
python3 tools/identity/reuse.py "$work/export"
```

Review the summaries and update the dated counts and examples before replacing a snapshot. In a clean checkout, install the new tables and build both clients together.

```sh
cp "$work/export/"*.parquet data/
cp "$work/export/index-summary.json" data/identity-summary.json
cp "$work/export/reuse-summary.json" data/
python3 tools/identity/cross.py --out "$work/export"
cp "$work/export/gguf_cross_reuse.parquet" "$work/export/reuse-cross-summary.json" data/
python3 tools/identity/build.py dist/identity --source "$work/export/digests.json.gz"
python3 tools/identity/test_identity.py
python3 tools/identity/verify.py
```

The browser uses [hash-wasm 4.13.0](https://www.npmjs.com/package/hash-wasm/v/4.13.0) under its [MIT license](../../docs/identify/hash-wasm-LICENSE.txt). The builder checks the vendored bundle and license against pinned digests. The CLI uses Python’s standard library. See [data terms](../../data/LICENSE.md) for the compiled index and the rights retained by model publishers.
