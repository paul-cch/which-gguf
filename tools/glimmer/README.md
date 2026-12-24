# Can Muse Glimmer use less than 1 GiB for vision?

[Download the two vision files](https://huggingface.co/paulccg/Muse-Glimmer-1.5-30B-mmproj-GGUF) · [Plan total memory](https://paul-cch.github.io/which-gguf/muse-glimmer/) · [Measure KV and DFlash-2](memory.md)

[Meta's INT4 release](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa) has a 1.66 GB vision file. It mixes Q4_1, Q8_0, BF16 and F32. We start from [Unsloth's BF16 projector](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/tree/3fd47b689ebdc2e160b537717cae869a85e1811a) for [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B). We use the same text weights throughout. The text model, its cache and its compute buffers all require additional memory.

## How we chose the formats

1. [images.py](images.py) builds eight fixed samples from [scikit-image 0.26.0](https://scikit-image.org/docs/stable/api/skimage.data.html). The longest side is at most 480 pixels. [activations.cpp](activations.cpp) uses the CPU evaluation callback in llama.cpp's multimodal library to record the mean square of each input channel to each BF16 matrix. At a 256-token image cap we observed 6,424 rows per encoder matrix and 1,606 per output matrix.
2. [convert.cpp](convert.cpp) samples the midpoints of 192 equal intervals of output rows in each matrix. For each of Q3_K, IQ4_XS, Q4_K, Q5_K and Q6_K, it quantizes these rows with ggml's importance weights. It divides the weighted sum of squared reconstruction errors by the weighted sum of squared original values. Both sums weight each input channel by its observed mean square.
3. [allocate.py](allocate.py) uses a multiple-choice knapsack algorithm. The cost of a candidate is its error ratio times the square root of the number of 256-value blocks in that matrix. The three output matrices must use Q5_K or higher. These are engineering choices. Minimizing this proxy does not optimize the quality of generated answers.
4. **Compact** allows 1,000,000,000 bytes. **Wide** allows 1,073,741,824 bytes and excludes Q3_K. The budgets include 18,098,176 bytes of unchanged F32 tensors and an allowance of 65,536 bytes for metadata. We quantize all 303 matrices using the chosen layouts and retain all 507 F32 tensors. [verify.py](verify.py) uses the separate NumPy decoders in gguf-py to check the layouts, every decoded row and the 303 sampled costs.

### Four images outside calibration

[compare.py](compare.py) compares the 6,656-dimensional vectors emitted for each token at the **default** image limit (1,024). For each image we report the mean, fifth percentile and minimum cosine to BF16 and the Frobenius norm of the difference divided by the BF16 norm. The [four images](../../data/glimmer-features.csv) produced 98, 187, 324 and 255 tokens respectively. Giving each image equal weight, mean cosine was 0.9795 for INT4, 0.9269 for Compact and 0.9628 for Wide. Compact dropped to 0.8788 on the camera image. Individual tokens can be much further from the reference.

Meta's INT4 and Unsloth's BF16 also differ in one of 510 same-format tensors, `mm.2.weight`, stored as BF16 by both. The comparisons with INT4 measure differences between releases. The two new variants share the same BF16 parent.

## ChartQA results

[**Does Q8 vision change the answer?**](unsloth.md) In our follow-up, Unsloth Q8_0 matched BF16 on 94 of 100 answers and Q4_K_M matched it on 90. The Q8 file used 1.68 GiB less peak server RAM. [Inspect the six differences](https://paul-cch.github.io/which-gguf/muse-glimmer/?a=q8&b=bf16#answers) or [compare all 15 pairs](../../data/glimmer-pairs.csv).

### Original four-file study

With the same IQ3_XXS text file and a 256-token image limit, Compact saved 633.53 MiB on disk and 633.54 MiB of planned CPU memory compared with Meta INT4. The highest server RSS fell from 13,118,500 to 12,470,188 KiB, a difference of 633.12 MiB. This is the high-water mark of the whole process in each run. It includes the text model.

| Vision file | Exact / 100 | Relaxed / 100 | Human relaxed / 50 | Machine relaxed / 50 | Same as INT4 / 100 | Length limit |
|---|---:|---:|---:|---:|---:|---:|
| Meta INT4 | 54 | 59 | 27 | 32 | 100 | 1 |
| Compact | 54 | 61 | 29 | 32 | 91 | 1 |
| Wide | 54 | 61 | 29 | 32 | 92 | 1 |
| Unsloth BF16 | 54 | 61 | 29 | 32 | 89 | 2 |

Compact and Meta INT4 differed on nine questions. Compact gained two exact matches and lost two. Under relaxed scoring it gained two matches and lost none. All 400 responses count, including five that reached the length limit. None was empty. These figures describe a small, fixed sample. A two-question difference is too small to recommend a file on accuracy alone.

[Explore the paired changes](https://paul-cch.github.io/which-gguf/muse-glimmer/#answers) · [Original 400 records](https://github.com/paul-cch/which-gguf/releases/download/glimmer-v1.1/glimmer-chartqa.csv) · [All 600 records](../../data/glimmer_chartqa.parquet) · [Protocol committed before scoring](https://github.com/paul-cch/which-gguf/blob/13da2abc0e1fcb5cd7f4c7a0f5c038ef9698c589/tools/glimmer/README.md#paired-chartqa-protocol)

## Paired ChartQA protocol

We fixed the following comparison before scoring any of these 100 questions with Glimmer. The four unrelated feature images above were already measured. One extra question from each group at rank 51 is reserved for a startup and timing check.

1. Use the same [ChartQA test split and sample](../vision/chartqa.md#protocol) as the previous Qwen4 experiment. Within each group, rank the 1,250 rows by SHA-256 of `which-gguf-chartqa-v1/{i}` in UTF-8, substituting the decimal zero-based row index for `{i}`. Alternate the first 50 human questions with the first 50 machine questions. Keep every selected question. This sample covers 99 unique charts.
2. Use [Magnitude's IQ3_XXS text file](https://huggingface.co/magnitudedev/Muse-Glimmer-1.5-30B-GGUF/tree/a0b873f58bfa56735dbf948ca50f84178e1c7754/IQ3_XXS) and [llama-server b13638](https://github.com/ggml-org/llama.cpp/releases/tag/b13638). The primary comparison is Compact vs Meta INT4. Additional comparisons use Wide and Unsloth BF16. Hold the text model, image, question and decoding settings constant. Compare to both INT4 and BF16.
3. Run [answers.py](answers.py) on Linux CPU with four threads, no weight repacking, one sequence, no prompt cache, F16 KV, Flash Attention, 4,096 context, batches of 512, microbatches of 128, **256 image tokens maximum**, low reasoning effort and reasoning budget zero. Pass the original PNG followed by the question and the instruction below. Use greedy decoding, seed 44 and at most 64 generated tokens. Include empty and length-limited replies and report their counts.
4. Compare final answer strings after trimming outer whitespace and lowercasing. Count exact matches, relaxed matches and changed answers, including gains and losses. Use the [same scoring function](../vision/chartqa.py) for all runs. For a finite nonzero numeric target, relaxed scoring accepts a relative error up to 5%. A trailing percent sign divides the number by 100. Other targets, including zero, require an exact string match. Keep punctuation and units.

> Answer with the shortest possible word, phrase or number. Do not explain.

The sample covers 4% of one public split. It can reveal differences in generated answers. It cannot establish equivalence, general visual quality or training-set independence. Scores across the Qwen4 and Glimmer studies use different inference settings and image budgets.

## Reproduce the conversion

Use a fresh work directory on Linux x86-64, Python 3.12 and a C++17 compiler with OpenMP. Review the [upstream license](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/LICENSE), [usage policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md), [image credits](https://scikit-image.org/docs/stable/api/skimage.data.html) and [ChartQA terms](https://huggingface.co/datasets/HuggingFaceM4/ChartQA). The full comparison uses over 20 GB of inputs and generated files. Use the pinned binaries for reproducibility. Different math libraries and CPU backends can change output bytes.

```sh
umask 077
export WORKDIR="$PWD/.work" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
python3 -m pip install -r tools/requirements.txt numpy==2.5.5 Pillow==13.0.0 tqdm PyYAML
tools/build-planner.sh
```

Follow [the official binary extraction steps](../vision/README.md#exact-build-used-for-the-published-file) to set `LLAMA_LIB_DIR`, `LD_LIBRARY_PATH` and `GGML_BACKEND_PATH`, then run these commands from the repository root in the same shell.

```sh
tools/vision/build.sh
tools/glimmer/build.sh
g="$WORKDIR/glimmer"
v="$WORKDIR/vision"
base=https://huggingface.co
repo=Muse-Glimmer-1.5-30B-GGUF
text=Muse-Glimmer-1.5-30B-IQ3_XXS.gguf
bf16=mmproj-Muse-Glimmer-1.5-30B-BF16.gguf
int4=mmproj-Muse-Glimmer-1.5-30B-INT4.gguf
curl -fL "$base/unsloth/$repo/resolve/3fd47b689ebdc2e160b537717cae869a85e1811a/$bf16" -o "$g/$bf16"
curl -fL "$base/meta-models/$repo/resolve/916bf4e6737f6e99751310a7d4c569f21da516aa/$int4" -o "$g/$int4"
curl -fL "$base/magnitudedev/$repo/resolve/a0b873f58bfa56735dbf948ca50f84178e1c7754/IQ3_XXS/$text" -o "$g/$text"
echo "96ae317bb6741636efe642451abe709c223b6d435977b0ba3134e0483ad2f057  $g/$bf16" | sha256sum -c -
echo "7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827  $g/$int4" | sha256sum -c -
echo "f2e16f3fdda411b990fb04526c3515382f00a2fe6e30a0e3bfeeebdb2afc8f98  $g/$text" | sha256sum -c -
curl -fL https://files.pythonhosted.org/packages/a1/b4/2528bb43c67d48053a7a649a9666432dc307d66ba02e3a6d5c40f46655df/scikit_image-0.26.0.tar.gz -o "$g/images.tar.gz"
python3 tools/glimmer/images.py "$g/images.tar.gz" "$g/samples"
"$g/activations" "$g/$text" "$g/$bf16" 256 "$g/moments.tsv" "$g"/samples/cal-*.rgb
"$g/convert" "$g/$bf16" "$g/moments.tsv" > "$g/scores.csv"
python3 tools/glimmer/allocate.py "$g/scores.csv" "$g/compact.tsv"
python3 tools/glimmer/allocate.py "$g/scores.csv" "$g/wide.tsv" --bytes 1073741824 --no-q3
for variant in compact wide; do
    f="$g/glimmer-$variant.gguf"
    "$g/convert" "$g/$bf16" "$g/moments.tsv" "$g/$variant.tsv" "$f"
    python3 tools/glimmer/verify.py "$g/$bf16" "$g/moments.tsv" "$g/scores.csv" "$g/$variant.tsv" "$f"
    sha256sum "$f"
done
```

[answers.py](answers.py) lists the expected digests of all four files. The following Bash loop runs the image check at the default cap, then retrieves the pinned test split for the separate 256-token answer check. The last command starts the model on a private Unix socket. It can take hours on CPU.

```bash
for variant in int4 compact bf16 wide; do
    f="glimmer-$variant.gguf"
    if [[ $variant == int4 ]]; then f="$int4"; fi
    if [[ $variant == bf16 ]]; then f="$bf16"; fi
    args=()
    for image in "$g"/samples/test-*.rgb; do
        stem=$(basename "$image" .rgb)
        args+=("$image" "$g/samples/$variant-$stem.bin")
    done
    "$v/encode" "$g/$text" "$g/$f" "${args[@]}"
done
python3 tools/glimmer/compare.py "$g/samples" "$g/features.csv"
curl -fL "$base/datasets/HuggingFaceM4/ChartQA/resolve/b605b6e08b57faf4359aeb2fe6a3ca595f99b6c5/data/test-00000-of-00001-e2cd0b7a0f9eb20d.parquet" -o "$g/chartqa.parquet"
python3 tools/glimmer/answers.py --files "$g" --server "$LLAMA_LIB_DIR/llama-server" --private "$g/private"
```

Rerunning the last command after an interruption reuses matching checkpoints. Keep the logs, images, questions, reference labels and model answers private. The public data contains row IDs, image hashes, scores, agreement flags and run measurements.

## Verify the scores

Run `python3 tools/glimmer/summary.py` from the repository root with PyArrow installed. It checks all six trials for each question against the earlier sample index, recomputes paired gains and losses and compares the CSV with the Parquet and browser data. It requires no model or images.

If you ran the full evaluation with the pinned inputs, use the independent [audit](audit.py) to recalculate scores from the private replies and reference labels. We checked all 400 records this way. The original four-file CSV has SHA-256 `fb2b480bcc9575987327c47844d21f46584023a7cebf30c2c13dffe23e0b92e2`. Timing and memory readings will vary on a new run.

```sh
python3 tools/glimmer/audit.py --private "$g/private" --test "$g/chartqa.parquet"
```

Continue with the [Q8 and Q4 instructions](unsloth.md#rerun-q8-and-q4-after-the-four-file-study) to check the other 200 replies. The [six-file CSV](../../data/glimmer-chartqa.csv) preserves all 400 original records and includes agreement flags for all six files. Its SHA-256 is `9708f624bf068fc54ec68d8ef03dffe07526ece5a98e8c7fd491296f0d994f3b`.
