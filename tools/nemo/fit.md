# Fit the Mistral 5 Nano vision file in 1 GiB

The [NemoChonk Nano 95B A7B Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) image encoder and projector can share a 1 GiB download. The mixed GGUF takes **1,073,666,624 bytes**, 75,200 bytes below the limit. It needs a compatible text GGUF. Image processing also needs working memory.

The [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/001e8a39c5a0559a4da5683056bcc5547f0a2a18/LICENSE.md) covers the model and derivatives. Attribution notice **2026 - Mistral**. Review sections 2 and 3 for the model-as-a-service and revenue conditions, definitions and exceptions. The conversion retains the full notice in its header.

## How the file stays under budget

1. [activations.cpp](activations.cpp) runs the unmodified BF16 projector on eight scikit-image examples with a 256-token image limit. This gives 1,622 projected patches. For each of 212 matrices it records the mean squared input per channel. The encoder sees four rows per final patch before spatial merging.
2. [convert.cpp](convert.cpp) samples the midpoint of 192 equal intervals of output rows in each matrix. For each of Q3_K, IQ4_XS, Q4_K, Q5_K and Q6_K it measures the squared reconstruction error divided by the original squared magnitude. Both sums weight each input channel by its mean square from step 1.
3. [allocate.py](allocate.py) chooses one encoding per matrix with a multiple-choice knapsack algorithm. The cost is the measured error ratio times the square root of the number of 256-value blocks. This weighting is a design choice. It gives larger matrices more influence. The search excludes Q3_K and keeps both final projection matrices at Q5_K or higher. It reserves 72,445,952 bytes for unchanged F32 tensors and 65,536 bytes for metadata.
4. The solution uses 91 Q4_K matrices, 99 Q5_K and 22 IQ4_XS. The writer copies the other 65 tensors byte for byte. [verify.py](verify.py) decodes **1,651,507,200** converted weights with gguf-py, checks the layout, sizes and license, and reproduces all 212 selected sample errors. The largest full-matrix weighted squared error ratio was 0.00419.

This optimizes a sampled measure of weight error. The procedure never sees the evaluation charts or text answers. It makes no guarantee about accuracy.

## Rebuild with the published calibration

Use a fresh Linux x86-64 checkout of this repository, Python 3.12 and a C++17 compiler with OpenMP. Run from the repository root in Bash. This path needs the 3.38 GB BF16 vision file and a few small tables. It skips calibration and requires no text weights.

```bash
set -euo pipefail
export WORKDIR="$PWD/.work" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m pip install -r tools/requirements.txt numpy==2.5.5 Pillow==13.0.0 tqdm PyYAML
tools/build-planner.sh
```

Follow [the official binary extraction steps](../vision/README.md#exact-build-used-for-the-published-file) to set `LLAMA_LIB_DIR`, `LD_LIBRARY_PATH` and `GGML_BACKEND_PATH` for llama.cpp b13638. The measurements used the Haswell backend. Different kernels can produce different bytes.

```bash
bash tools/nemo/build.sh
bash tools/vision/build.sh
t="$PWD/tools/nemo"
w="$WORKDIR/nemo"
hf=https://huggingface.co
base=NemoChonk-Nano-95B-A7B-Preview
upstream="$hf/unsloth/$base-GGUF/resolve/230bd63684ec5070de38c6feecec8ce2767de429"
release="$hf/paulccg/$base-mmproj-GGUF/resolve/v1.0"
curl -fL "$upstream/mmproj-BF16.gguf" -o "$w/BF16.gguf"
curl -fL "$release/LICENSE.md" -o "$w/LICENSE.md"
curl -fL "$release/calibration/means.tsv.gz" -o "$w/means.tsv.gz"
gzip -dc "$w/means.tsv.gz" > "$w/means.tsv"
curl -fL "$release/calibration/scores.csv" -o "$w/scores.csv"
(
  cd "$w"
  sha256sum -c - <<'CHECK'
6fe2ba6703c7530629e338d7e6cbb5e31a3bce8140872798fd75f21f2f70d38b  LICENSE.md
6bbdcc3e5c69bc909d19fbd9f7eaaf35096018354398ec723198d932b0b1087b  BF16.gguf
63b5da48b3b70999c72f326b0542fb631b3927c7c5ebc8d0e3d6482806defd17  means.tsv
1b3e2fa7274da8107bfb2e5966602efbb55d10b28b2b90a7e7f62c2f85da8182  scores.csv
CHECK
  python3 "$t/allocate.py" scores.csv fit.tsv --no-q3 --bytes 1073741824
  ./convert BF16.gguf means.tsv fit.tsv fit.gguf
  python3 "$t/verify.py" BF16.gguf means.tsv scores.csv fit.tsv fit.gguf
  sha256sum fit.gguf
)
```

The published SHA-256 is `f9ff649cd96227bc4f9c000c933ff5426a5d0b0e042da245b841bb988eeaa85a`.

## Compare the image features

Continue in the same shell. The comparison adds [ggml-org’s Q8_0 projector](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/f3fb9c7ea5b4f026692ac12c81666e7692a6ed2b/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf) and 28 images. [feature_run.py](feature_run.py) verifies the 19,272,320-byte header of Unsloth’s UD-IQ2_XXS text GGUF. It creates a temporary sparse file for llama.cpp to read the vocabulary and dimensions with text weights disabled. Use a sparse-file filesystem. Keep placeholders out of inference and distribution.

```bash
other="$hf/ggml-org/$base-GGUF/resolve/f3fb9c7ea5b4f026692ac12c81666e7692a6ed2b"
curl -fL "$other/mmproj-$base-Q8_0.gguf" -o "$w/Q8.gguf"
curl -fL https://files.pythonhosted.org/packages/a1/b4/2528bb43c67d48053a7a649a9666432dc307d66ba02e3a6d5c40f46655df/scikit_image-0.26.0.tar.gz -o "$w/images.tar.gz"
python3 tools/glimmer/images.py "$w/images.tar.gz" "$w/samples" > "$w/images.txt"
charts="$hf/datasets/HuggingFaceM4/ChartQA/resolve/b605b6e08b57faf4359aeb2fe6a3ca595f99b6c5"
curl -fL "$charts/data/test-00000-of-00001-e2cd0b7a0f9eb20d.parquet" -o "$w/chartqa.parquet"
echo "efcf31333368c485eb569ec7bd4cc3694bd0e8e1a06c503124b51d27c924491d  $w/chartqa.parquet" | sha256sum -c -
python3 "$t/charts.py" "$w/chartqa.parquet" "$w/charts" > "$w/charts.txt"
export OMP_NUM_THREADS=2
for variant in bf16 q8 fit; do
  python3 "$t/feature_run.py" "$variant"
done
python3 "$t/compare.py" "$w" "$w/samples" "$w/features.csv"
python3 "$t/fit_plans.py" "$w" "$w/fit-plans.csv"
```

The [comparison](compare.py) matches the 3,072-dimensional vector for every patch of the same image. It excludes the fixed separators between rows. The reported image-token count includes those separators, so it can exceed 256. Each image contributes one mean cosine, a fifth percentile, a minimum and a relative error (the norm of the difference divided by the norm of the BF16 array). Each image has equal weight in the mean across images.

The four scikit-image checks use different files from calibration. The 24 [ChartQA](https://huggingface.co/datasets/HuggingFaceM4/ChartQA) inputs are the first 12 examples per group from the [fixed sample](../vision/chartqa.md#protocol). No question or answer goes into the encoder. The Q8 file comes from a different publisher, so its differences from BF16 can include conversion choices. The measurements stop before language decoding.

## Regenerate the calibration

To check the original means and scores after preparing the input images, use an empty output directory. The two tables come from the BF16 file alone.

```bash
mkdir "$w/recalibrated"
ln -s "$w/activations" "$w/BF16.gguf" "$w/recalibrated/"
python3 "$t/feature_run.py" cal --folder "$w/recalibrated"
OMP_NUM_THREADS=1 "$w/convert" "$w/BF16.gguf" "$w/recalibrated/means.tsv" > "$w/recalibrated/scores.csv"
sha256sum "$w/recalibrated/means.tsv" "$w/recalibrated/scores.csv"
```
