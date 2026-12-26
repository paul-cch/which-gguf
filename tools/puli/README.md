# Loyal Puli 1.5 and Puli 30B in llama.cpp

## Puli 1.5

**Check which Q4_K_M you have.** [Loyal’s release](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B-GGUF) and the Which GGUF? conversion have the same filename. Loyal’s file is 16.94 GB. Ours is 19.25 GB. They have different weights and checksums. The [file picker](https://paul-cch.github.io/which-gguf/loyal-puli-1-5/) checks the length and first 64 KiB on your device. It keeps downloads in separate folders and generates the right whole-file check.

**Using a GPU?** [Compare 54 settings per file](https://paul-cch.github.io/which-gguf/loyal-puli-1-5/split/) or [run the 96 KB checker](split/) with your own llama.cpp backend before you download either Q4. The example uses software Vulkan. The table below covers CPU memory.

| GGUF | Download | 2K with F16 | 128K with F16 |
| --- | ---: | ---: | ---: |
| [Loyal TQ1_G](ternary/) | 7.60 GB | 7.22 GiB | 8.86 GiB |
| Loyal Q4_K_M | 16.94 GB | 15.97 GiB | 17.61 GiB |
| Which GGUF? Q4_K_M | 19.25 GB | 18.13 GiB | 19.77 GiB |
| Loyal Q5_K_M | 19.81 GB | 18.65 GiB | 20.29 GiB |
| Loyal Q6_K | 22.87 GB | 21.50 GiB | 23.14 GiB |
| Loyal Q8_0 | 29.61 GB | 27.78 GiB | 29.42 GiB |

These figures cover model, cache and compute buffers on CPU. Keep extra RAM for the runtime and OS. We checked [all 84 standard Loyal plans](../../data/puli-1.5-loyal-memory.csv) with b13638’s `llama-fit-params` using sparse files built from headers. We haven’t run those four models. The 7.60 GB TQ1_G needs [Loyal’s llama.cpp patch](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B-GGUF#run-the-ternary-file). Our [AVX2 Linux kit](ternary/) includes that patch on b13449. [Check its 63 CPU plans](ternary/memory.csv), [try the notebook](ternary/quickstart.ipynb) or [compare the measured results](https://paul-cch.github.io/which-gguf/loyal-puli-1-5/#tested-tq). Powered by Loyal Puli 1.5 by [Loyal](https://loyal.ai).

To reproduce the table for Loyal’s four standard files, [build the planner](../build-planner.sh) and run the following from the root of this repo. Use a sparse-file filesystem and put llama.cpp b13638 on your path. This fetches bounded prefixes from the [pinned release](../../data/puli-1.5-loyal.json). Full-file SHA-256 values come from the Hub. Q5_K_M, Q6_K and Q8_0 have identical first 64 KiB, so file length matters.

```sh
python3 -IB tools/puli/official_plans.py --out loyal.csv --fit-params "$(command -v llama-fit-params)"
diff -u data/puli-1.5-loyal-memory.csv loyal.csv
```

[Check the 500K and 1M input traces](context/long.md) or generate the same retrieval challenge offline. All five official GGUFs declare 131,072 positions. These longer checks cover the packed CUDA runner’s input handling and tensor shapes on CPU.

Already have the packed files? [Serve a local chat API](server/) with the original 6.98 GB, or [convert those files to GGUF](#reuse-a-local-checkpoint). For the API you can also use the published GGUF with llama-server b13638.

**Using the packed CUDA runner?** [Why Puli 1.5 says 131K and how a reply cap changes cache memory](context/). The original runner can reserve 13 GiB for full attention alone on a short question.

**Based on Loyal Puli 1.5 by [Loyal](https://loyal.ai).** Which GGUF? undoes the rotation of the packed projections and quantizes the restored weights to mixed Q4_K_M. This independent conversion runs the text model in stock llama.cpp. The [Linux CPU runner](../../puli-cpu/) can read the original packing directly.

[Download the 19.25 GB GGUF](https://huggingface.co/paulccg/Loyal-Puli-1.5-30B-GGUF) · [Check the memory plan](../../data/puli-1.5-memory.csv) · [See the eight answers scored](../../data/puli-1.5-batch.json)

Read the [source license](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/blob/a3a0fa4d2e87904e685058327d790f532a07efcf/LICENSE-NAL.txt) and [usage policy](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/blob/a3a0fa4d2e87904e685058327d790f532a07efcf/USAGE_POLICY.md) before downloading. The model is for adults. Sections 10 and 11 cover attribution and restrictions involving Anthropic. Keep the model credit visible on private runs too.

With llama.cpp b13638 on your path, run [the launcher](run-1.5.sh) from the directory containing the GGUF. It prints the credit, selects the CPU, sets a 2,048-token context and passes low `reasoning_effort` to Puli 1.5’s embedded template. Set `PULI_GGUF` to use another file path.

```sh
hf download paulccg/Loyal-Puli-1.5-30B-GGUF Loyal-Puli-1.5-30B-Q4_K_M.gguf run.sh SHA256SUMS --local-dir Puli-GGUF
(cd Puli-GGUF && sha256sum -c SHA256SUMS && bash run.sh)
```

The planned buffers use 18.13 GiB at 2K with an F16 cache. Leave room for your OS and runtime. The [Puli 1.5 configuration](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/blob/a3a0fa4d2e87904e685058327d790f532a07efcf/config.json) specifies 1,048,576 positions. [Loyal advertises 131K](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/tree/a3a0fa4d2e87904e685058327d790f532a07efcf). The 256K rows in the CSV measure buffer allocation only. We ran short prompts at 2K.

## Puli 30B (1.0)

Based on Loyal Puli 30B by [Loyal](https://loyal.ai). Which GGUF? restores the input basis of each packed projection and quantizes the result to mixed Q4_K_M for llama.cpp. This independent conversion supports text only.

**Using the packed CUDA runner?** [Check CUDA and your existing files](cuda/). Loyal fixed the README checksum for fresh downloads. The checker can prepare a separate run folder if you have the affected 23 December snapshot.

**Already have the model?** [Serve the original files, the AVX2 layout or the GGUF](server/) with a local Chat Completions API on Linux. We tested history, direct replies and streaming on all three.

The [original checkpoint](https://huggingface.co/LoyalAI/Loyal-Puli-30B/tree/4050012f91e3fb088446b4938b4fbb3553564bc0) uses its own ternary representation. A standard Muse Glimmer GGUF uses different operations. The 19.25 GB GGUF trades download size for compatibility and adds another round of quantization. To keep the 7 GB download on x86-64 Linux, use the [packed CPU runner](../../puli-cpu/) instead.

Read the [source license](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/4050012f91e3fb088446b4938b4fbb3553564bc0/LICENSE-NAL.txt) and [usage policy](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/4050012f91e3fb088446b4938b4fbb3553564bc0/USAGE_POLICY.md) before downloading. Sections 10 and 11 cover model credit and restrictions involving Anthropic. Keep the credit and description of changes in any distribution. The MIT license covers the independent code here.

[Download the GGUF](https://huggingface.co/paulccg/Loyal-Puli-30B-GGUF) · [Set your context and get the command](https://paul-cch.github.io/which-gguf/loyal-puli-30b/#layout=gguf&ram=24&reserve=3&ctx=2048&kv=f16) · [See the eight-answer comparison](probes.md)

## What changes in the file

1. [model.py](model.py) pins the upstream checksum manifest and license. Each packed file must match its SHA-256 digest. The tool reads SafeTensors, JSON and the chat template. It runs no Python from the model repository.
2. [convert.py](convert.py) and [pack.cpp](pack.cpp) decode five trits per byte, including groups that cross row boundaries. They restore the row reference, logarithmic block scale and per-group gain. Separate paths decode the three-bit embedding table, four-bit projections and signed eight-bit matrices.
3. For each row, a normalized 512-point Walsh–Hadamard transform undoes the rotation. Multiplication by the learned per-channel diagonal restores the original input basis. The query and key rows are rearranged for the rotary layout expected by llama.cpp.
4. The converter rounds each reconstructed row to BF16 and quantizes with GGML. The 156 feed-forward matrices use Q4_K. The other 262 matrices use Q8_0, including the embeddings and output head. All 313 normalization vectors use F32. These choices mirror the tensor inventory of [ggml-org’s Muse Glimmer Q4_K_M](https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF).
5. We retain each release’s tokenizer, sampling defaults, configured context size and chat template. The first release specifies 131,072 positions. The checkpoint has 52 layers. Every fourth layer uses full attention. The other layers use a 2,048-token sliding window.

## Build and check

Run from the root of this repository on Linux x86-64. Allow about 24 GB of free disk space with streaming enabled. The converter works a layer at a time without materializing a dense 56 GB checkpoint. Use Python 3.12 and a C++17 compiler. The example selects Puli 1.5. Set `PULI_RELEASE=1.0` for the older model, which remains the default. Keep the variable set for the whole conversion and verification.

```sh
umask 077
export WORKDIR="$PWD/.work"
export PULI_RELEASE=1.5
export OPENBLAS_NUM_THREADS=1
python3 -m pip install numpy==2.5.5 ml-dtypes==0.7.0 safetensors==0.8.0 \
  tokenizers==1.0.0 requests==2.34.2 PyYAML==6.0.5 Pillow==13.0.0 tqdm==4.70.2
tools/build-planner.sh
export PYTHONPATH="$WORKDIR/llama.cpp/gguf-py"
export LLAMA_LIB_DIR="$WORKDIR/build/bin"
cmake --build "$WORKDIR/build" --target llama-tokenize -j 2
tools/puli/build.sh
python3 tools/puli/convert.py --download --stream
case "$PULI_RELEASE" in
  1.0) p="$WORKDIR/puli"; model="$p/Loyal-Puli-30B-Q4_K_M.gguf" ;;
  1.5) p="$WORKDIR/puli-1.5"; model="$p/Loyal-Puli-1.5-30B-Q4_K_M.gguf" ;;
esac
python3 tools/puli/verify.py --download --gguf "$model" --tokenizer "$LLAMA_LIB_DIR/llama-tokenize"
python3 tools/puli/plans.py
(cd "$p" && sha256sum -c gguf-SHA256SUMS)
```

For the exact quantizer libraries used here, follow the [b13638 instructions](../vision/README.md#exact-build-used-for-the-published-file) after building the planner and before building the converter. The pinned source checkout supplies gguf-py and the matching headers. Optimizations can differ across CPUs and compilers. A resumed run checks its converter, native library, header and existing tensor digests.

With `--stream`, the converter discards only packed inputs it fetched for this run, after writing the corresponding checkpoint. The verifier may need to fetch four files again. Leave off `--stream` to retain all of them. Use a fresh working directory or one holding the exact pinned source. The tool refuses to replace a finished GGUF.

### Reuse a local checkpoint

Keep the original weights in place. In the build steps above, stop after `tools/puli/build.sh`. Run the following in the same shell, pointing `src` at the directory containing `SHA256SUMS`, the license, tokenizer and packed files. Choose a separate working directory with room for the 19.25 GB output and build files. A read-only folder or a Hugging Face cache snapshot with symbolic links works.

```sh
case "$PULI_RELEASE" in
  1.0) src=./Puli; p="$WORKDIR/puli"; model="$p/Loyal-Puli-30B-Q4_K_M.gguf" ;;
  1.5) src=./Puli1.5; p="$WORKDIR/puli-1.5"; model="$p/Loyal-Puli-1.5-30B-Q4_K_M.gguf" ;;
esac
python3 tools/puli/convert.py --source-dir "$src" &&
python3 tools/puli/verify.py --source-dir "$src" --gguf "$model" --tokenizer "$LLAMA_LIB_DIR/llama-tokenize" &&
(cd "$p" && sha256sum -c gguf-SHA256SUMS)
```

`--source-dir` verifies each input it uses. It rejects missing or changed files, a mismatched release and combinations with `--download` or `--stream`. For 1.0 it accepts the original list, [Loyal’s new list](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/c3f0671a235f6a97c7be62a547ed7cb2117b607a/SHA256SUMS) and the separate [CUDA run folder](cuda/#prepare-a-run-folder). Only the README hash differs. The GGUF header keeps the original conversion revision. The conversion record includes the actual checksum list’s digest.

In [the local-source checks](../../data/puli-local-conversion.json), we reproduced both GGUF headers and the full `blk.0.attn_gate.weight` tensor for each release. For each model we checked 198 selected rows and 93 token IDs. We compared the 1.5 rows with the complete GGUF. For 1.0, we repeated the independent arithmetic and token checks. We did not rebuild either entire file for this change. With the build dependencies installed, `python3 tools/puli/test_source.py` checks file handling without any weights.

## What the checks cover

- `verification.json` reports byte lengths, digests and reconstruction errors for the finished tensors. Every encoded row goes through GGML validation. Matrix errors compare the stored weights with the restored BF16 rows.
- [verify.py](verify.py) reconstructs 198 selected rows independently in float64 using a dense Sylvester matrix. It checks the stored bytes, separately decodes GGML blocks with gguf-py and compares 93 token IDs across six multilingual and code examples.
- [plans.py](plans.py) writes `memory.csv` for seven contexts from 2K through 128K and a further 256K plan for Puli 1.5, with F16, Q8_0 and Q4_0 caches. Each total counts model, context and compute allocations for one CPU sequence, Flash Attention, 512 batch tokens and a 128-token microbatch. Repacked model bytes are already included. The total excludes other process memory, operating system use and any transient duplication when repacking.
- [The Puli 1.0 short-answer protocol](probes.md) checks whether the software can generate usable completions. A correct tensor conversion alone cannot establish that.

## Reproduce the Puli 1.5 check

Install the [CPU runner](../../puli-cpu/) for the reference tokenizer and template. Use the same `WORKDIR`, `p` and `model` from the 1.5 build. Use the [official Linux b13638 libraries](../vision/README.md#exact-build-used-for-the-published-file) for this step. Set `LLAMA_LIB_DIR` to the directory containing the libraries and `llama-tokenize`. The command below selects the Haswell backend on AVX2 Linux.

```sh
export LD_LIBRARY_PATH="$LLAMA_LIB_DIR"
export GGML_BACKEND_PATH="$LLAMA_LIB_DIR/libggml-cpu-haswell.so"
c++ -O2 -Wall -Wextra -Werror -std=c++17 \
  -I"$WORKDIR/llama.cpp/include" -I"$WORKDIR/llama.cpp/ggml/include" \
  tools/puli/batch.cpp -L"$LLAMA_LIB_DIR" -lllama -lggml -lggml-base -o "$p/puli-batch"
python3 tools/puli/batch.py --files "$p" --gguf "$model" --batch "$p/puli-batch" \
  --tokenizer "$LLAMA_LIB_DIR/llama-tokenize" --out "$p/answers.json"
```

[The eight prompts and targets](probe.py) cover addition, copying, a capital city, Spanish, counting, JSON extraction, a color and sorting. The test fixes the template date at 24 December 2026, requests low effort, opens the answer channel and compares the prompt IDs with llama-tokenize. The first 149 tokens are shared. Eight independent sequences use a single 2,048-token context, greedy decoding, up to 16 new tokens, F16 cache, two CPU threads, no repacking and 512-token batches and microbatches.

All eight outputs were nonempty and stopped. Seven matched after normalization. The model missed the copying target `K7Q9`. This is a smoke test. Batch size can change rounding and generated text. The 1.0 tests used independent llama-completion processes. These numbers cannot rank the two releases.

## Short retrieval test

**Powered by Loyal Puli 1.5 by [Loyal](https://loyal.ai)** with quantized activations. I asked the compact CPU runner to copy three six-digit codes from a [31-row register](context/long.md#try-a-prompt). With a 96-token reply limit, the default command got all three right in order. With `--think low`, the model used the entire budget and returned none of them.

| CPU runner 0.3.1 | Input tokens | Generated tokens | Codes found | Exact answer |
|---|---:|---:|---:|---|
| [Default](../../data/puli-1.5-retrieval-direct.json) | 515 | 9 | 3 of 3 | Yes |
| [`--think low`](../../data/puli-1.5-retrieval-512.json) | 512 | 96 | 0 of 3 | No |

Both runs used the same question, weights, greedy decoding and low effort. I checked the input token IDs. The default [appends three tokens](../../puli-cpu/puli_cpu/cli.py#L88-L89) that start the visible answer. With `--think low`, the model can spend some of its reply budget thinking first.

This is one short question with two templates. It tells us nothing about retrieval at 500K or 1M tokens. Both runs used two CPU threads, a 1,776 MiB memory limit and a 64 MiB swap limit. Including startup, the default took 25 minutes 44 seconds and the other run took 99 minutes 14 seconds. These timings include other work on the same host.

Install [CPU runner 0.3.1](../../puli-cpu/), review the [terms](../../puli-cpu/#start-with-the-698-gb-puli-15-download) and [verify the prompt kit](context/long.md). Run from the folder containing `Puli1.5` and `puli-context.pyz`. The CPU runner inserts the current date into the template. We ran this on 25 December 2026. Use `512` when scoring both files. It identifies the question before the runner adds the three tokens.

```sh
python3 -I puli-context.pyz 512 --save puli-512.txt
puli-cpu --model-dir Puli1.5 --compact --threads 2 --max-tokens 96 - < puli-512.txt > direct.txt
python3 -I puli-context.pyz 512 --score direct.txt
puli-cpu --model-dir Puli1.5 --compact --threads 2 --think low --max-tokens 96 - < puli-512.txt > low.txt
python3 -I puli-context.pyz 512 --score low.txt
```

## Compare the packed and repacked CPU paths

**Powered by Loyal Puli 1.5 by [Loyal](https://loyal.ai).** The [CPU runner](../../puli-cpu/) quantizes activations. With `--compact`, it maps the unmodified checkpoint and decodes each ternary row as needed. This trades compute time for lower memory use. [Open the notebook](https://colab.research.google.com/github/paul-cch/which-gguf/blob/puli-cpu-v0.3.1/puli-cpu/quickstart-1.5.ipynb) or [read its code](../../puli-cpu/quickstart-1.5.ipynb). The notebook checks for 8 GiB of available RAM and 9 GiB of free disk.

[Our Puli 1.5 test with CPU runner 0.3.1](../../data/puli-1.5-compact-v0.3.1.json) used 2 CPU threads with a 2,100 MiB memory limit and a 64 MiB swap limit. Both answers matched. Peak process RSS was 2.04 GiB. It took **598.9 seconds** to check the files, prepare the model, process two questions and stop. A tight memory limit forces repeated disk reads. For everyday use, leave enough RAM for the 6.95 GB of weights, runtime and cache. This test shows that paging works. It gives no speed estimate for a machine with more RAM.

To reproduce the arithmetic check, install the 0.3.1 CPU runner and point [check_compact.py](check_compact.py) at the verified original files. The check compares eight embedding rows and feeds five synthetic vectors into each projection in two layers. We tested layers 0 and 51 for [1.5](../../data/puli-1.5-kernels.json), and 0 and 49 for [1.0](../../data/puli-1.0-kernels.json), including a signed 8-bit path in layer 49. Each comparison covered 1,239,040 outputs across two activation modes. All matched between compact and repacked layouts. This covers selected layers. Whole-model outputs can differ between implementations.

```sh
python3 tools/puli/check_compact.py ./Puli1.5
printf '%s\n' 'What is 17 + 25? Reply with just the number.' 'What is the capital of Japan? One word.' /quit | \
  puli-cpu --model-dir ./Puli1.5 --release 1.5 --compact --threads 2 --max-tokens 8 --seed 44 --interactive
```
