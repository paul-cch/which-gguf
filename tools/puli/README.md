# Converting Loyal Puli 30B to GGUF

Based on Loyal Puli 30B by [Loyal](https://loyal.ai). Which GGUF? restores the input basis of each packed projection and quantizes the result to mixed Q4_K_M for llama.cpp. This independent conversion supports text only.

**Using the packed CUDA runner?** [Fix the README checksum error and test the GPU kernels](cuda/) with your existing download. The check keeps all 55 original weight files in place.

**Already have the model?** [Serve the original files, the AVX2 layout or the GGUF](server/) with a local Chat Completions API on Linux. We tested history, direct replies and streaming on all three.

The [original checkpoint](https://huggingface.co/LoyalAI/Loyal-Puli-30B/tree/4050012f91e3fb088446b4938b4fbb3553564bc0) uses its own ternary representation. A standard Muse Glimmer GGUF uses different operations. The 19.25 GB GGUF trades download size for compatibility and adds another round of quantization. To keep the 7 GB download on x86-64 Linux, use the [packed CPU runner](../../puli-cpu/) instead.

Read the [source license](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/4050012f91e3fb088446b4938b4fbb3553564bc0/LICENSE-NAL.txt) and [usage policy](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/4050012f91e3fb088446b4938b4fbb3553564bc0/USAGE_POLICY.md) before downloading. Sections 10 and 11 cover model credit and restrictions involving Anthropic. Keep the credit and description of changes in any distribution. The MIT license covers the independent code here.

[Download the GGUF](https://huggingface.co/paulccg/Loyal-Puli-30B-GGUF) · [Set your context and get the command](https://paul-cch.github.io/which-gguf/loyal-puli-30b/#layout=gguf&ram=24&reserve=3&ctx=2048&kv=f16) · [See the eight-answer comparison](probes.md)

## What changes in the file

1. [model.py](model.py) pins the upstream checksum manifest and license. Each packed file must match its SHA-256 digest. The tool reads SafeTensors, JSON and the chat template. It runs no Python from the model repository.
2. [convert.py](convert.py) and [pack.cpp](pack.cpp) decode five trits per byte, including groups that cross row boundaries. They restore the row reference, logarithmic block scale and per-group gain. Separate paths decode the three-bit embedding table, four-bit projections and signed eight-bit matrices.
3. For each row, a normalized 512-point Walsh–Hadamard transform undoes the rotation. Multiplication by the learned per-channel diagonal restores the original input basis. The query and key rows are rearranged for the rotary layout expected by llama.cpp.
4. The converter rounds each reconstructed row to BF16 and quantizes with GGML. The 156 feed-forward matrices use Q4_K. The other 262 matrices use Q8_0, including the embeddings and output head. All 313 normalization vectors use F32. These choices mirror the tensor inventory of [ggml-org’s Muse Glimmer Q4_K_M](https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF).
5. The tokenizer, sampling defaults, 131,072-token context limit and chat template come from Puli. The checkpoint has 52 layers. Every fourth layer uses full attention. The other layers use a 2,048-token sliding window.

## Build and check

Run from the root of this repository on Linux x86-64. Allow about 24 GB of free disk space with streaming enabled. The converter works a layer at a time without materializing a dense 56 GB checkpoint. Use Python 3.12 and a C++17 compiler.

```sh
umask 077
export WORKDIR="$PWD/.work"
export OPENBLAS_NUM_THREADS=1
python3 -m pip install numpy==2.5.5 ml-dtypes==0.7.0 safetensors==0.8.0 \
  tokenizers==1.0.0 requests==2.34.2 PyYAML==6.0.5 Pillow==13.0.0 tqdm==4.70.2
tools/build-planner.sh
export PYTHONPATH="$WORKDIR/llama.cpp/gguf-py"
export LLAMA_LIB_DIR="$WORKDIR/build/bin"
cmake --build "$WORKDIR/build" --target llama-tokenize -j 2
tools/puli/build.sh
python3 tools/puli/convert.py --download --stream
p="$WORKDIR/puli"
model="$p/Loyal-Puli-30B-Q4_K_M.gguf"
python3 tools/puli/verify.py --download --gguf "$model" --tokenizer "$LLAMA_LIB_DIR/llama-tokenize"
python3 tools/puli/plans.py
(cd "$p" && sha256sum -c gguf-SHA256SUMS)
```

For the exact quantizer libraries used here, follow the [b13638 instructions](../vision/README.md#exact-build-used-for-the-published-file) after building the planner and before building the converter. The pinned source checkout supplies gguf-py and the matching headers. Optimizations can differ across CPUs and compilers. A resumed run checks its converter, native library, header and existing tensor digests.

With `--stream`, the converter discards only packed inputs it fetched for this run, after writing the corresponding checkpoint. The verifier may need to fetch four files again. Leave off `--stream` to retain all of them. Use a fresh working directory or one holding the exact pinned source. The tool refuses to replace a finished GGUF.

## What the checks cover

- `verification.json` reports byte lengths, digests and reconstruction errors for the finished tensors. Every encoded row goes through GGML validation. Matrix errors compare the stored weights with the restored BF16 rows.
- [verify.py](verify.py) reconstructs 198 selected rows independently in float64 using a dense Sylvester matrix. It checks the stored bytes, separately decodes GGML blocks with gguf-py and compares 93 token IDs across six multilingual and code examples.
- [plans.py](plans.py) writes `memory.csv` for seven contexts from 2K through 128K, with F16, Q8_0 and Q4_0 caches. Each total counts model, context and compute allocations for one CPU sequence, Flash Attention, 512 batch tokens and a 128-token microbatch. Repacked model bytes are already included. The total excludes other process memory, operating system use and any transient duplication when repacking.
- [The short-answer protocol](probes.md) checks whether the software can generate usable completions. A correct tensor conversion alone cannot establish that.
