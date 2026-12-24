# Does a Cascade 3 GGUF add an extra token?

**Every one of 127 builds inserted `<s>` before the first message in llama.cpp b13638.** All 4,572 prompt checks matched NVIDIA’s corrected tokenizer after adding one launch option. If you have an affected file, append this to your existing `llama-server` command and restart the server.

```sh
--override-kv tokenizer.ggml.add_bos_token=bool:false
```

[Check a file in your browser](https://paul-cch.github.io/which-gguf/cascade-3/) · [Get the offline HTML and Python checker](https://github.com/paul-cch/which-gguf/releases/tag/cascade-v1.0) · [Compare file sizes and RAM](https://paul-cch.github.io/which-gguf/cascade-3/#compare)

[NVIDIA confirmed](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/discussions/17#6b2c487841bdb9e44b5883d4) that the chat should start with `<|im_start|>` (ID 10) and [removed the automatic beginning-of-sequence token](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/commit/39e6b2a13da5389420ba7d3f1c2eb7200c2f1a1f) (ID 1). Existing GGUFs can still have the old setting. New conversions may already have the fix. Thanks to [apollo-mg and aisysit](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/discussions/17) for the original report and investigation.

## Check the file or the running server

Open [cascade-3.html](https://github.com/paul-cch/which-gguf/releases/download/cascade-v1.0/cascade-3.html) offline, or download [cascade-check.pyz](https://github.com/paul-cch/which-gguf/releases/download/cascade-v1.0/cascade-check.pyz). Verify the file you saved against [SHA256SUMS](https://github.com/paul-cch/which-gguf/releases/download/cascade-v1.0/SHA256SUMS). The Python tool needs Python 3.10 or later and no packages.

```sh
python3 cascade-check.pyz --model "/path/to/first.gguf"
python3 cascade-check.pyz --port 8080 --quick
python3 cascade-check.pyz --port 8080 --json
```

1. **File check.** Choose the first part of a fully local GGUF. Both tools compare its length and a SHA-256 of its header with the [pinned inventory](sources.json). They recognize the original header and a copy with only the BOS flag changed. Four pairs have indistinguishable sizes and headers. Both candidates are shown in those cases. The check reads at most 8 MiB and never edits the file. It cannot verify the weights or other parts. The browser also checks the architecture, special tokens, flag and template hash of unlisted files. The Python tool limits file matches to known headers.
2. **Server check.** Use the local server’s port or `--socket /path/to/llama.sock`. The client sends five sample chats with `--quick` or all 36 without it. It calls [llama-server](https://github.com/ggml-org/llama.cpp/blob/b13638/tools/server/README.md) at `127.0.0.1` or the Unix socket. It compares tokens reconstructed with `/apply-template` and `/tokenize` against NVIDIA’s reference and checks the count from `/v1/chat/completions/input_tokens`. The count endpoint does not expose the server’s internal IDs. No completion or model download is requested. For a trusted local server requiring a key, set `NEMO_CHECK_API_KEY` in your environment and add `--with-key`.
3. **Results.** If every server case says `extra_bos`, try the option above and repeat the check. `match` means both the reconstructed sequence and reported count agree. A rejection, count conflict or different sequence warrants checking the server version, model, template and settings. The command exits with 0 for a known file or a complete server match, 1 for an unknown file or any mismatching case, and 2 for an error.

We tested all 127 real headers and 127 copies with the flag changed in memory. We also loaded the real tokenizer in a small model fixture with zero-valued weights. The local server check reported 36 extra initial tokens across 36 cases before the override and 36 matches afterwards. All nine K/V choices in the CPU command passed the five quick tokenizer checks at 2K with that fixture.

## What the token test measures

The snapshot covers 127 builds in 18 public repositories from 17 publishers on 24 December 2026. One build has two parts. We excluded seven small calibration files. The [first-file table](../../data/cascade-3-files.csv) records the source revision, file size, weight bytes, expert types, header digest and both scores. This is a fixed sample. A publisher can replace a file under the same name.

[reference.py](reference.py) renders 12 text histories with thinking set to default, on and off. They cover empty and nonempty system messages, whitespace, code, Unicode, multiple turns, reasoning history, function definitions and a tool result. Some settings render the same text. These 36 cases yield 20 distinct reference sequences.

1. We used Transformers 5.27.1, tokenizers 0.23.3 and Jinja 3.1.6 with [NVIDIA revision 382ac0c](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/tree/382ac0c782af4bf77e1648df08cbfd219b99dcf1). Direct chat tokenization agreed with encoding the rendered text both with and without automatic special tokens. A second check with tokenizers 1.0.0 gave the same IDs.
2. [tokenize.cpp](tokenize.cpp) loads the original vocabulary and template from each GGUF without inference. It calls the b13638 server library’s chat parser and prompt tokenizer. All files carried NVIDIA’s 10,667-byte template. We compared the rendered text and every ID with the reference, then repeated with the metadata override.
3. [The compact report](../../data/cascade-3-prompts.json) stores each distinct result stream once. Each build points to its two streams. A sequence hash is SHA-256 over consecutive little-endian unsigned 32-bit token IDs. The full [Parquet table](../../data/cascade-3-prompts.parquet) expands those references into 9,144 rows.

| Setting | Cases | Exact matches | One extra initial ID 1 | Other mismatches |
| --- | ---: | ---: | ---: | ---: |
| Original GGUF | 4,572 | 0 | 4,572 | 0 |
| Automatic BOS off | 4,572 | 4,572 | 0 | 0 |

For “Hi” with thinking left at its default, the original starts with `1, 10, 25708, 1010` and uses 17 tokens. After the change it starts with `10, 25708, 1010` and uses 16. The test stops at prompt construction. We cannot infer effects on answer quality, generation speed or tool execution.

## Why is bartowski’s Q6_K almost the size of Q8_0?

[kalle07 and hellork discussed the file sizes](https://huggingface.co/bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF/discussions/1). We compared the [pinned tensor directories](https://huggingface.co/bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF/tree/c7f1d2f6a84bee199e8f31f2d7ae92b308beb1f5). Both files store all 46 routed expert projections in Q8_0. Those projections alone occupy 31,210,733,568 bytes per file.

| Build | File bytes | Expert types | CPU plan at 32K with F16 |
| --- | ---: | --- | ---: |
| Q6_K | 33,553,505,536 | Q8_0 | 31.50 GiB |
| Q8_0 | 33,585,503,488 | Q8_0 | 31.53 GiB |

Only 12 `ssm_out.weight` tensors change format. Each takes 9,031,680 bytes in Q6_K and 11,698,176 bytes in Q8_0. Multiplying the difference by 12 accounts for all **31,997,952 bytes**. The other 389 tensors have matching names, shapes and formats. Equal storage does not establish equal values.

The [two Q4 formats](https://paul-cch.github.io/which-gguf/cascade-3/?a=5cbf353d79c5&b=03a38c83897f#compare) differ by 6.45 GB. Q4_0 uses Q4_0 and Q4_1 for the experts. Q4_K_M uses Q5_0 and Q8_0. Check the actual layout before estimating memory from a filename.

## Read the CPU and tensor tables

Join each table on `first_sha256`, the publisher’s SHA-256 for the first part. The publisher’s full-file hashes are identifiers. We independently hashed the retrieved headers.

1. [Files](../../data/cascade-3-files.parquet) has one row per build. Of 127 builds, 121 have a standard layout with 2,944 routed experts across 23 blocks. Five [spacecatjp builds](https://huggingface.co/spacecatjp/Nemotron-Labs-Cascade-3-30B-A3B-GGUF/tree/f453ee9f728f7c6d3bdba38fee400b3574351769) have wider, padded projections and extra tensors. One [anik-jha build](https://huggingface.co/anik-jha/Nemotron-Labs-Cascade-3-30B-A3B-16GB-GGUF/tree/b1b399f786a6bbed2a639ceaed0ec209e25fc488) prunes the expert count to 1,472.
2. [Tensors](../../data/cascade-3-tensors.parquet) has 51,157 rows. `part` starts at 1. `offset` is the absolute byte position within that part. `size` excludes padding. The four dimensions use GGML order.
3. [Plans](../../data/cascade-3-plans.parquet) has 11,430 rows. We queried llama.cpp’s CPU allocation plan for every combination of F16, Q8_0 and Q4_0 keys and values at ten power-of-two contexts from 2K through 1M. Each uses one slot, four threads, Flash Attention, 512/128 batches, no repacking and no speculative draft. The browser command also turns off cross-slot prompt caching and context checkpoints.

Sum `weights + state + compute` for the planned bytes. The state includes recurrent state and the attention cache. Allow additional memory for the OS, model metadata and runtime overhead. A plan cannot establish actual peak residency, GPU use, correctness of the weights or effective long-context performance.

## Verify the published data offline

From the repository root with Python 3.12, PyArrow 27.0.0 and Node 24, use a new output directory.

```sh
mkdir cascade-out
python3 tools/cascade/export.py
node --test tests/cascade.test.js
python3 tools/cascade/offline.py cascade-out/cascade-3.html
python3 tools/cascade/bundle.py cascade-out/cascade-check.pyz
```

The exporter checks both Parquet tables against the original CSV digests, independently derives the browser index, expands the prompt streams and verifies the file summary. The JavaScript test reconstructs the original plan CSV hash from the browser calculator. It also checks malformed files, header ambiguity, size differences and shared links.

## Reproduce the original measurements

Use Linux x86-64, a C++17 compiler, Git, curl, util-linux and a sparse filesystem. The two optional full replays below each transfer 1,003,858,688 bytes of prefixes. Each processes one build at a time and creates disposable sparse files with the original logical size. Never use these files for inference or copy them onto a filesystem that expands holes. The scripts reject unexpected ranges and header digests.

### Prepare llama.cpp

Use [b13638](https://github.com/ggml-org/llama.cpp/releases/tag/b13638). We linked the official CPU libraries at `cbe12fcef` against headers from `5c9cd370b`. We checked 12 relevant server, chat, parser and tokenizer source files for byte equality across those revisions. The commands below use the tagged source. The Haswell CPU backend requires compatible hardware.

```sh
export WORKDIR="$(mktemp -d)"
git clone --branch b13638 --depth 1 https://github.com/ggml-org/llama.cpp "$WORKDIR/llama.cpp"
curl -fL https://github.com/ggml-org/llama.cpp/releases/download/b13638/llama-b13638-bin-ubuntu-x64.tar.gz -o "$WORKDIR/llama.tar.gz"
echo "62c807f09f4450e346cbd288115e13950ff49f4ff8ad6bf86650ed4eb7aa09e4  $WORKDIR/llama.tar.gz" | sha256sum -c -
tar -xzf "$WORKDIR/llama.tar.gz" -C "$WORKDIR"
export LLAMA_LIB_DIR="$WORKDIR/llama-b13638"
export LD_LIBRARY_PATH="$LLAMA_LIB_DIR"
export GGML_BACKEND_PATH="$LLAMA_LIB_DIR/libggml-cpu-haswell.so"
bash tools/cascade/build.sh
bash tools/cascade/build-memory.sh
```

### Compare prompts

In an isolated Python environment install the pinned packages. The five reference files are listed in [sources.json](sources.json). The script checks their SHA-256 values before using them locally. It never imports remote model code.

```sh
python3 -m pip install 'transformers==5.27.1' 'tokenizers==0.23.3' 'jinja2==3.1.6' 'pyarrow==27.0.0'
mkdir "$WORKDIR/reference"
base=https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/resolve/382ac0c782af4bf77e1648df08cbfd219b99dcf1
for f in tokenizer.json tokenizer_config.json special_tokens_map.json chat_template.jinja config.json
do
  curl -fsSL "$base/$f" -o "$WORKDIR/reference/$f"
done
HF_HUB_OFFLINE=1 python3 tools/cascade/reference.py "$WORKDIR/reference" "$WORKDIR/oracle.json"
python3 tools/cascade/study.py --binary "$WORKDIR/cascade/tokenize" \
  --reference "$WORKDIR/oracle.json" --temp "$WORKDIR" --fetch-headers \
  --out "$WORKDIR/checks.json"
cmp "$WORKDIR/checks.json" data/cascade-3-prompts.json
```

To test just the first file, add `--only 7c339b1f80e0087f77f35e75eaf4479d0970d4ee775e9390a2b93e7483548b48` to the study command and skip the full-report comparison. That replay fetches a 7,895,712-byte header.

### Recreate CPU and tensor tables

```sh
python3 tools/cascade/layouts.py --binaries "$WORKDIR/cascade" \
  --temp "$WORKDIR" --out "$WORKDIR/layouts" --fetch-headers
python3 tools/cascade/export.py --from-csv "$WORKDIR/layouts"
```

Only the measurements, synthetic cases, source identifiers and structural facts are redistributed. Project code uses the [MIT license](../../LICENSE). Original data contributions use [CC0](../../data/LICENSE.md). Follow [NVIDIA’s model terms](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/tree/382ac0c782af4bf77e1648df08cbfd219b99dcf1) and the publisher’s terms for any weights you use.
