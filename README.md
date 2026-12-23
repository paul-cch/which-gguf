# Which GGUF?

**Find a local LLM that fits your memory before you download it.** Pick your RAM, context length and KV cache. The picker shows which files fit, how much memory is left and the exact llama.cpp command to run.

[Open on Hugging Face](https://huggingface.co/spaces/paulccg/which-gguf) · [Check a GGUF file or URL](https://paulccg-which-gguf.static.hf.space/inspect.html) · [CLI](#command-line) · [Agent skill](#agent-skill) · [Dataset](https://huggingface.co/datasets/paulccg/which-gguf)

## Why check the context window?

The smaller of these two downloads needs three times the memory at 128K tokens. Both files use `Q4_K_M` weights. With an F16 cache, Qwen3 reserves 18 GiB for context state alone. Qwen3.5 reserves 4.05 GiB.

| Unsloth GGUF | Disk | 8K | 32K | 128K |
|---|---:|---:|---:|---:|
| Qwen3-4B-Instruct-2507 | 2.33 | 3.53 | 6.91 | **20.43** |
| Qwen3.5-4B | 2.55 | 2.97 | 3.72 | **6.75** |

Sizes are in GiB. Context columns show planned CPU buffers. [Compare these files](https://paulccg-which-gguf.static.hf.space/#repo=unsloth/Qwen3-4B-Instruct-2507-GGUF&quant=Q4_K_M&ctx=131072&memory=16&reserve=3&kv=f16&device=cpu&pin=unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M&pin=unsloth/Qwen3.5-4B-GGUF:Q4_K_M), then change the cache to Q8. The same two plans drop to 12.00 and 4.87 GiB. Compressed caches can affect quality and require backend support.

**[Q8 KV cache or Q3 weights?](https://paul-cch.github.io/which-gguf/cache-vs-weights/)** Across 56 matched model pairs, changing the cache saved more memory in 7 cases at 8K tokens and 42 at 128K. Explore each pair in the interactive guide, [download all 392 comparisons](docs/cache-vs-weights/pairs.csv), or reproduce them with `python3 tools/compare_cache.py`.

**[Why two Qwen4 Q8_0 downloads differ by 10 GiB](https://paul-cch.github.io/which-gguf/qwen4-gguf-sizes/)**. A single embedding table accounts for 93% of the gap. Compare storage formats, split files and CPU plans across four publishers.

[![Which GGUF showing a 6.47 GiB CPU plan for Qwen3.5-9B and a grid of file sizes and context windows](media/preview.png)](https://huggingface.co/spaces/paulccg/which-gguf)

## Find a file

1. Set the memory of one device and how much to keep free. Use the actual space left after the OS, other apps and runtime overhead. Mac and GPU modes give rough estimates based on CPU plans.
2. Select your context length. Search for a model, paste an indexed Hugging Face file URL or press `/` to focus the search box. **Fits 4-bit+** filters out models that require heavier compression.
3. Pick a cell in the grid. **Files & details** lists the parts, storage types, revision, SHA-256 values and a command for the exact snapshot. The quick command uses the publisher’s current file.
4. **Compare** keeps up to four files side by side. **Share** saves a PNG or copies a link with the setup and comparison. Searches stay in the tab.

[Four examples for 16 GiB machines](https://huggingface.co/collections/paulccg/which-gguf-local-llms-on-16-gib-of-ram-6b2b12e2f4cc786c141c8023) · [Qwen3.5-9B at 256K](https://paulccg-which-gguf.static.hf.space/#repo=unsloth/Qwen3.5-9B-GGUF&quant=Q4_K_M&ctx=262144&memory=16&reserve=3&kv=q8_0&device=cpu) · [A two-part Qwen4 build](https://paulccg-which-gguf.static.hf.space/#repo=unsloth/Qwen4-35B-A3B-GGUF&quant=UD-Q4_K_M&ctx=32768&memory=48&reserve=4&kv=f16&device=cpu)

The picker runs locally in the browser. The hosted version fetches a public index from Hugging Face. The [offline picker](https://github.com/paul-cch/which-gguf/releases/latest/download/which-gguf.html) includes the data, code and fonts. Save it and open it directly without a server. Neither version of the picker runs a model or downloads weights.

## Browser inspector

[Drop a local GGUF](https://paulccg-which-gguf.static.hf.space/inspect.html) or [try a public file outside the index](https://paulccg-which-gguf.static.hf.space/inspect.html#url=https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF/blob/7be6f65f1db715fe5dc5a4634c0d459b4eed42ec/SmolLM2-360M-Instruct-Q4_K_M.gguf&ctx=8192&kv=f16). The inspector runs a WebAssembly build of llama.cpp in a worker. Choose a cell for the command, or save the full memory map as a CSV.

1. **Local files** stay on your device. For split models, select all parts at once. The browser reads up to 32 MiB from the first file and 1 MiB from each additional part. The [offline inspector](https://github.com/paul-cch/which-gguf/releases/latest/download/check-gguf.html) includes the engine. Save it next to the offline picker to switch between the two pages.
2. **Public links** can point to an ungated Hugging Face model, its file list or a GGUF. Select **Find files** to look up the revision, then **Check memory** to request up to 20 MiB from the first part and 256 KiB from each additional part. A prefix can include weight bytes. Shared links prefill the form and leave both requests up to you.
3. **Results** estimate CPU buffers. For example, the 258 MiB SmolLM2-360M file above needs 605 MiB of planned buffers at 8K with an F16 cache. All nine browser plans for that file matched the native planner. The inspector reads the header and tensor directory. It cannot verify the weights or predict the model’s accuracy.

The inspector needs a current browser with WebAssembly memory64. It accepts up to 32 standard GGUF parts and limits Wasm memory to 512 MiB. It can reject unusual splits, oversized headers and unsupported architectures. Browser support was checked in Chromium, Firefox and WebKit with a real local file and networking disabled.

### How close are the two planners?

The [browser replay](data/browser-checks.csv) covered every indexed build. Context and compute buffers matched Linux x86-64 byte for byte in all 46,032 plans. Weight buffers matched in 2,127 of 2,185 builds. Linux reserved an extra 140.625 to 756 MiB for the other 58, spread across Gemma 4, Gemma 3n, LFM2 MoE and Qwen3.5. The biggest gap was on Gemma 4 31B.

When a file matches one of those 58 builds, switch between **Linux x86-64** and **Browser** to see how the difference affects fit. The larger estimate appears first unless a shared link specifies a view. The CSV records your choice. The match checks each shard’s length and header digest locally, then checks the browser’s weight total. A changed header or unavailable Web Crypto leaves the browser estimate alone. A header match says nothing about the contents of the weights or peak RAM during inference.

### Link from a model card

[![Check GGUF memory](docs/check-ram.svg)](https://paulccg-which-gguf.static.hf.space/inspect.html#url=https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF)

Use **Share → Copy Markdown badge** for an indexed setup or **Copy Markdown badge** after checking a public file. Paste it into a README or model card. To let readers choose among all files in a repository, replace the example repository in this link.

```md
[![Check GGUF memory](https://paul-cch.github.io/which-gguf/check-ram.svg)](https://paulccg-which-gguf.static.hf.space/inspect.html#url=https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF)
```

## Command line

The [standalone script](https://github.com/paul-cch/which-gguf/releases/latest/download/which_gguf.py) uses Python 3.10+ and the standard library. The first run downloads a checksum-verified index under 1 MB. A source checkout already includes it.

```sh
python3 which_gguf.py Qwen3.5-9B --memory 12 --context 32k
python3 which_gguf.py --memory 16 --reserve 3 --kv q8_0 --context 128k --limit 5
python3 which_gguf.py gemma --device mac --memory 24 --all --pinned --json
python3 which_gguf.py unsloth/Qwen3-4B-Instruct-2507-GGUF --check --quant Q4_K_M --memory 16 --context 128k
```

The last command checks one exact build. It shows a 7.43 GiB shortfall, the memory cost of each cache and the longest sampled F16 window that fits. The CLI withholds the run command for an over-budget result. An empty JSON list with `--check` means the index has no matching plan.

To install the `which-gguf` command in a Python environment, run `python3 -m pip install .` in this repository. For a one-off run with [uv](https://docs.astral.sh/uv/), use the tagged source.

```sh
uvx --from git+https://github.com/paul-cch/which-gguf.git@v1.2.0 which-gguf --memory 16 --context 32k
```

The CLI prints a suggestion per model and defaults to files labelled four bits or above. Use `--all` for individual builds, `--quant Q4_K_M` for an exact label or `--offline` to require bundled or cached data. A common quantization gets priority over another file of the same model. Ordering makes no claim about model quality.

Only running the suggested command downloads weights. It requires a recent [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/docs/install.md). The pinned option also needs the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli). Review the files and the publisher’s terms first.

## Agent skill

The [Which GGUF skill](skills/which-gguf/SKILL.md) helps coding assistants check a file and explain alternatives before downloading weights. For example, ask “Can I run Qwen3-4B-Instruct-2507 Q4_K_M at 128K on a 16 GiB laptop if I leave 3 GiB free? Show me the effect of changing just the cache.”

For Codex, install in the current project with the [skills CLI](https://github.com/vercel-labs/skills) and Node 22.20+. The skill uses the installed CLI or `uvx`.

```sh
npx skills add paul-cch/which-gguf --skill which-gguf --agent codex
```

For offline use, [download the skill bundle](https://github.com/paul-cch/which-gguf/releases/latest/download/which-gguf-skill.zip). Extract its `which-gguf` folder into your assistant’s skills directory. It includes the Python script, the verified index and licenses. Rebuild it with `python3 tools/skill_bundle.py`.

## Method

The 23 December 2026 snapshot contains **46,032 plans for 2,185 GGUF builds** from 157 public repositories. It covers 115 model names, 33 architectures, 72 quantization labels and 199 split builds. This is a curated sample. Different publishers may distribute identical files.

The [collector](tools/collect.py) reads bounded byte ranges from pinned GGUFs. It checks the metadata, tensor directory, expected length and shard order. Temporary sparse files let the [native planner](tools/planner.cpp) call [llama.cpp at 5c9cd37](https://github.com/ggml-org/llama.cpp/tree/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098) with `no_alloc` on Linux x86-64. The planner runs once per distinct set of publisher hashes. See the [source manifest](data/sources.tsv), [exclusions](data/exclusions.tsv) and [column definitions](hub/dataset.md#what-one-row-means).

- **Planned bytes** equal model buffers plus context state plus compute buffers. This includes CPU repacking and counts weights eligible for on-demand reads. Some of those pages may stay off RAM.
- **Settings** use a single text sequence, 512 batch tokens, 128 microbatch tokens, Flash Attention on and full sliding-window allocation off. Windows double from 2K through 256K up to the declared limit. K and V use F16, Q8_0 or Q4_0. Some architectures also keep recurrent state.
- **Fit** compares integer bytes against the chosen memory pool minus the reserve. Less than 0.5 GiB spare is marked tight. Each GiB is 2³⁰ bytes and 1K tokens means 1,024 tokens. Missing plans stay blank.

Peak resident memory depends on paging, runtime version, threads and other allocations. Metal, CUDA and partial offload can change the split across devices. A declared context length also says little about accuracy at that length. The estimator excludes vision projectors, draft models and adapters.

### Six checks with real weights

For six small models the pinned planner’s three estimates matched the loaded llama.cpp buffers byte for byte. A separate [llama-cli b13638](https://github.com/ggml-org/llama.cpp/releases/tag/b13638) run with each model generated text. Linux `/usr/bin/time -v` recorded peak process memory. Here are the two measurements rounded to MiB. All six use `Q4_K_M` weights.

| Model | Context | Cache | Planned and loaded buffers | CLI peak RSS |
|---|---:|---|---:|---:|
| SmolLM2-135M-Instruct | 4K | F16 | 216 | 249 |
| Gemma 3 270M IT | 8K | Q4 | 382 | 348 |
| LFM2.5-350M | 16K | Q8 | 357 | 508 |
| Qwen3.5-0.8B | 32K | Q8 | 854 | 1,043 |
| Llama 3.2 1B Instruct | 8K | F16 | 1,089 | 1,563 |
| Qwen2.5-1.5B-Instruct | 16K | F16 | 1,591 | 2,030 |

[Raw measurements](data/runtime-checks.json) show why a reserve matters. These six small CPU runs cannot establish a safe margin for every model or backend.

## Use the data

Use the [Hugging Face dataset](https://huggingface.co/datasets/paulccg/which-gguf) or read [the Parquet file](data/gguf.parquet) directly. Each row describes one publisher, build, window and cache setting. The split is called `train` for compatibility.

```python
from datasets import load_dataset

plans = load_dataset("paulccg/which-gguf", revision="v1.0.0", split="train")
fits = plans.filter(lambda r: (
    r["quant"] == "Q4_K_M" and r["kv_type"] == "f16"
    and r["context_tokens"] == 32768 and r["total_bytes"] <= 13 * 2**30
))
print(len(fits))  # 64 builds
```

The [tensor_types subset](https://huggingface.co/datasets/paulccg/which-gguf/viewer/tensor_types/train) summarizes 1,209,147 tensor entries across 2,185 builds. See [the column definitions and sample query](hub/dataset.md#inside-a-gguf) or read the [second Parquet file](data/tensor_types.parquet). A Q4_K_M filename can include several encodings. For the 117 builds with that label, the median share of tensor bytes stored as Q4_K was 70.85%.

## Reproduce

For the data tools, use Linux, Python 3.12, Git, CMake, a C++17 compiler and `prlimit` from util-linux. The full collection reads several thousand public file prefixes and needs tens of gigabytes of scratch space. Use a fresh, unprivileged workspace. The default scratch directory is `.work`. Start with one build.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r tools/requirements.txt
tools/build-planner.sh
python3 tools/collect.py --match unsloth/Qwen3.5-9B-GGUF --limit 1
python3 tools/export.py --partial
```

Run `python3 tools/collect.py` without filters for the full snapshot, then `python3 tools/export.py` to regenerate the Parquet, JSON and CLI checksum. CPU features and backend versions can change the result. To repeat the loaded-buffer checks, put the six exact files in a directory and run `python3 tools/check_loaded.py /path/to/ggufs`.

Run `python3 tools/tensors.py` after the full collection to rebuild the storage table and Qwen4 comparison. It reads the cached GGUF directories with the same pinned library, checks tensor extents and totals, then groups the entries by type across all shards.

```sh
python3 -m unittest discover -s tests
node --test tests/*.test.js
python3 tools/offline.py
# Optional end-to-end checks with the network disabled
python3 -m pip install playwright
python3 -m playwright install chromium
python3 tests/browser.py
python3 tests/inspector.py /path/to/SmolLM2-135M-Instruct-Q4_K_M.gguf
```

The prebuilt browser engine is included. To rebuild it from the pinned llama.cpp checkout, activate [emsdk](https://emscripten.org/docs/getting_started/downloads.html) 7.0.5 and install Ninja. Run `tools/build-browser.sh`, then `python3 tools/offline.py`. The Wasm build uses a smaller scheduler input pool on a single CPU backend.

After collecting all headers and building the offline inspector, replay the cached tensor directories in Chromium. The worker receives the original file sizes and zero padding for read-ahead. Run the following to rebuild the comparison and package the matching header digests.

```sh
python3 tools/check_browser.py --full --output data/browser-checks.csv
python3 tools/repack.py
python3 tools/offline.py
```

## Contributing and reuse

[Report a mismatch or suggest a model](https://github.com/paul-cch/which-gguf/issues/new). Include a public file link, context, cache type, backend, llama.cpp build and the memory figure you compared. Omit private prompts, credentials and local paths.

Code is [MIT](LICENSE). The original numerical index is [CC0](data/LICENSE.md). Inter and IBM Plex Mono use the [SIL Open Font License](docs/fonts). See the [browser engine notices](docs/engine-licenses.txt) for llama.cpp, Emscripten and linked libraries. The original publishers retain their model terms. This repository distributes no weights.
