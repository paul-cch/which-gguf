# Loyal 6GB in a stock llama.cpp build

[LoyalAI/loyal-6gb](https://huggingface.co/LoyalAI/loyal-6gb/tree/5a1e0aadca6e25468146e0ef18e1f191102de693) stores 400 rotated matrices in TQ1_0. Its llama.cpp patch multiplies the activation by a vector of signs **after** the normalized Hadamard transform. We can make that multiplication once, when writing the file.

Let `W` be the stored matrix, `H` the transform and `D` a diagonal matrix of those signs. The original computes `W (D (H x))`. We store `W D` and use the standard identity sign mode. Multiplying a column by −1 swaps its positive and negative ternary entries. Zero stays zero. Credit for folding these signs goes to [Mogra AI](https://huggingface.co/mogra-ai/loyal-6gb-iphone), whose iPhone conversion uses TQ2_0. This implementation keeps the original TQ1_0 packing, scales, tokenizer and chat template.

[Optional multi-token prediction](mtp/) uses one extra 239 MB range from ggml-org’s Qwen3.8-27B draft. The combined model shares Loyal’s embedding and output weights. The original conversion below works entirely offline.

## Convert a local copy

Use Node.js 22 or later. No npm dependencies or network access are needed. Allow 7 GB of free space for the new file. Give it a new filename.

```sh
node docs/loyal-6gb/convert.mjs loyal-6gb.gguf Loyal-6GB-TQ1_0.gguf
```

The [converter](../../docs/loyal-6gb/fold.mjs) reads up to 16 MiB at a time. It checks SHA-256 on both sides of each of the 368 chunks. The first chunk contains the tensor directory and three sign vectors. Later chunks can split a row or even a single block. Indexing uses each byte's position within its original tensor.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| Original | 6,163,839,520 | `fd6c4ab8bad7bd626b70c14fe139818b2501c54ced96130672afc01aed8ec079` |
| Converted | 6,163,725,152 | `a1affbb388bcb199bb728271bf091f2bc1dba11fe6da183c06ccc01dcb0a3b1f` |

This recipe is specific to this revision. Signs applied **before** the transform require different math. A source size or digest mismatch stops conversion.

## Verify the weights independently

Use the [b13638 source and official CPU libraries](../vision/README.md#exact-build-used-for-the-published-file) for this step. Set `LLAMA_SRC` and `LLAMA_LIB_DIR` to those paths. Run commands from the repository root. Start in a fresh private directory when rebuilding the recipe.

```sh
umask 077
export WORKDIR="$PWD/.work"
export PYTHONPATH="$LLAMA_SRC/gguf-py"
export LD_LIBRARY_PATH="$LLAMA_LIB_DIR"
mkdir -p "$WORKDIR/loyal"
f="$WORKDIR/loyal"
node --test tools/loyal/test-fold.mjs
python3 tools/loyal/recipe.py loyal-6gb.gguf "$f/base.json"
node tools/loyal/record.mjs loyal-6gb.gguf "$f/base.json" "$f/rebuilt.gguf" "$f/recipe.json"
cmp "$f/recipe.json" docs/loyal-6gb/recipe.json
sha256sum loyal-6gb.gguf "$f/rebuilt.gguf"
tools/loyal/build.sh
"$f/verify" loyal-6gb.gguf "$f/rebuilt.gguf"
```

[verify.cpp](verify.cpp) uses GGML's TQ1_0 decoder on both files. It checks every transformed value against the original times its sign, every FP16 scale bit for bit and the bytes of all 451 untouched tensors. The full check covered 24,326,963,200 signed values, 95,027,200 scales and 1,021,249,536 untouched tensor bytes, with zero mismatches. That establishes the weight conversion. Runtime numerics also depend on how the backend processes the activations.

## Prediction comparison protocol

This protocol was fixed before the prediction run. The two comparisons distinguish the effect of folding the signs from the effect of also changing builds.

1. Run the original and the converted weights on the **same** CPU build of the [reference commit](https://github.com/ggml-org/llama.cpp/commit/1f1e6cb26a478c772d8d1c1d456f62ecd1a3be6c) with [Loyal's patch](https://huggingface.co/LoyalAI/loyal-6gb/blob/5a1e0aadca6e25468146e0ef18e1f191102de693/runtime/llama-cpp-explicit-post.patch). Then run the converted weights on [unmodified b13638](https://github.com/ggml-org/llama.cpp/releases/tag/b13638). Score both against the original on the patched build.
2. Linux x86-64 CPU, four threads, no weight repacking, Flash Attention, F16 cache, one sequence, context 2,048, batch 512 and microbatch 128. Use the same [scorer](score.cpp) compiled against each build's headers.
3. Tokenize the raw WikiText-2 test split as plain text with no special tokens added or parsed. For window `i` from 0 to 7, start at `floor(i × token_count / 8)`. Use a fresh context. Keep 512 tokens including a beginning-of-sequence token if required. Score positions 256–511 from true preceding tokens. This gives 2,048 predictions per condition.
4. Require the same token IDs. Report perplexity, correct and changed top choices, and forward KL divergence from the original over the entire vocabulary using float64 log-softmax on float32 logits. The original against itself must have zero changed choices and zero divergence. [Scoring code and analytic tests](../engram/quality.py) are shared with the Qwen4 study.
5. The sample checks numerical behavior on short English passages. It cannot establish long-context, chat, tool-use or GPU performance. Two models can give the same top choice with different probabilities.

### Reproduce the comparison

Place the two GGUFs and `wiki.test.raw` in `$inputs`. The [input list](../cache_study/inputs.py) identifies the exact raw archive. Use Python 3.12 with NumPy 2.5.5. Allow 8 GiB for private intermediate data. Successful runs retain only aggregate scores, checksums and logs. Inspect the patch before building. Set `$patch` to the downloaded patch and `$original` to a clean checkout of the reference commit.

```sh
test "$(git -C "$original" rev-parse HEAD)" = 1f1e6cb26a478c772d8d1c1d456f62ecd1a3be6c
echo "ca5c760cb0879a83279f9d0675892b1b8b9e0f7b62a736bb960a87f8784c39b6  $patch" | sha256sum -c -
git -C "$original" apply "$patch"
cmake -S "$original" -B "$f/build" -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_F16C=ON -DGGML_AVX2=ON -DGGML_FMA=ON \
  -DGGML_CCACHE=OFF -DGGML_OPENMP=ON -DGGML_CUDA=OFF -DGGML_METAL=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF \
  -DLLAMA_OPENSSL=OFF -DBUILD_SHARED_LIBS=ON
cmake --build "$f/build" --target llama -j 1
patched="$f/build/bin"
LLAMA_SRC="$original" LLAMA_LIB_DIR="$patched" tools/loyal/build-score.sh "$f/reference"
tools/loyal/build-score.sh "$f/stock"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
python3 tools/engram/check_scores.py
python3 tools/loyal/compare.py --files "$inputs" --private "$f/results" \
  --stock "$LLAMA_LIB_DIR" --backend "$LLAMA_LIB_DIR/libggml-cpu-haswell.so" \
  --stock-score "$f/stock" --patched "$patched" --patched-score "$f/reference"
```

WikiText-2 comes from Wikipedia contributors via Merity, Xiong, Bradbury and Socher, [Pointer Sentinel Mixture Models](https://arxiv.org/abs/1609.07843). See [WikiText](https://huggingface.co/datasets/Salesforce/wikitext) and [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The original text and model outputs stay local. The model and derivative retain the [Apache License 2.0](https://huggingface.co/LoyalAI/loyal-6gb/blob/main/LICENSE).

## Measured results

The [24 per-window rows](../../data/loyal-6gb-comparison.csv) cover 2,048 next-token positions per condition. The original with Loyal’s patch had perplexity 10.59639 and 1,028 correct top choices. The conversion on each build had perplexity 10.59678, 1,030 correct, 27 changed top choices and mean forward KL divergence of 0.0005363 nats per token relative to the original.

Each of the eight 512-token inputs was identical across all three runs. All 27 top-choice changes were present when switching the file on the same patched build. Changing the build with the converted file made no further difference to the capture. The [capture records](../../data/loyal-6gb-captures.json) contain the SHA-256 of each binary stream of token IDs and float32 logits, plus build, model, input and scorer digests. Both converted runs have the same digest. The original has a different one. This finding applies to these CPU builds and inputs.

Run `python3 tools/loyal/report.py` from the repository root to regenerate the [summary](../../data/loyal-6gb-scores.json) from the published records. It verifies the CSV digest, per-window pairing, starts, sample counts and condition identities. Perplexity is the exponential of the sum of all 2,048 token losses divided by 2,048. Use the fixed [prediction protocol](https://github.com/paul-cch/which-gguf/tree/f2c4f194f40ac966d1958daf3164d571e97fbb93/tools/loyal#prediction-comparison-protocol) for an independent run. Locally built binaries can have different hashes or numerical results.
