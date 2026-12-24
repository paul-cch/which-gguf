# A smaller Q8 vision file for Qwen4

[Download the projector](https://huggingface.co/paulccg/Qwen4-35B-A3B-mmproj-GGUF) · [Check the text model](https://huggingface.co/spaces/paulccg/which-gguf) · [How Qwen4 stores its weights](https://paul-cch.github.io/which-gguf/qwen4-gguf-sizes/)

Already have a BF16 file? [Can I reuse my Qwen4 mmproj?](reuse.md) compares 334 tensors across 53 repositories. [Check your copy in your browser](https://paul-cch.github.io/which-gguf/mmproj/).

A Q8_0 block stores 32 values. Each of the 27 feed-forward layers in the [Qwen4 vision encoder](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json) has 4,304 intermediate channels. That leaves half a block at the end of every row in the down projection. In the [ggml-org Q8_0 file](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/blob/3491e7cd686ae33d406931faf76db98fc6cb9c06/mmproj-Qwen4-35B-A3B-Q8_0.gguf) these matrices stay in F16 and take 255.34 MiB.

[convert.cpp](convert.cpp) adds 48 zero channels per layer. The resulting 4,352 values divide evenly into 32-value Q8 blocks and 256-value K blocks. We use both block sizes in the experiment. The change costs 5.71 MiB at BF16 and lets Q8_0 cover all 110 linear matrices. The file shrinks from 585.74 MiB for the standard Q8_0 to **469.09 MiB**.

## Why zero padding works

For an input vector `x`, one layer computes `D GELU(Ux + b) + c`. Append 48 zero rows to U and 48 zero entries to b. Append 48 zero columns to D. The 48 additional channels have no path to the output, and the original channels stay in the same order. No change to the text weights, vocabulary or 2,048-wide output is needed. A different matrix shape can still affect floating-point reductions. We check the unquantized padding control and measure quantization error separately.

1. [prepare.py](prepare.py) verifies the upstream [Unsloth BF16 conversion](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/3260a77d6f04ad2a5b227b1915b6a1d148140fad/mmproj-BF16.gguf) and all other downloaded inputs against pinned SHA-256 digests.
2. [verify.py](verify.py) reconstructs the padded arrays independently from the original values and compares all 334 tensors. The 81 resized tensors comprise 27 up matrices, 27 up biases and 27 down matrices. The script re-quantizes all 110 matrices with NumPy and checks for exact byte equality. The output retains 224 F32 tensors. The native GGUF writer stores four dimensions for each tensor, including trailing singleton dimensions.
3. [encode.cpp](encode.cpp) loads the actual vision weights with llama.cpp's multimodal library, runs image preprocessing and encoding, and saves the floating-point outputs. The two Qwen4 text headers supply model dimensions and vocabulary with `no_alloc`. No text weights are used for these feature comparisons.
4. [evaluate.py](evaluate.py) compares matching image tokens to BF16. For each image we report the mean, fifth percentile and minimum of the cosine similarities between matching vectors, along with the Frobenius norm of the difference divided by the BF16 norm. A mean near one can mask a large error in a single token. The results describe image features. They do not measure text generation, OCR accuracy, hallucination, video quality or generation speed.

## Reproduce the conversion

Use a Linux x86-64 checkout with Python 3.12, a C++17 compiler and the [pinned llama.cpp build](../../README.md#reproduce). The commands assume the repository root, a fresh working directory and a CPU build. Review the [upstream license](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/LICENSE) before downloading. The first conversion needs about 2.4 GB of working space including its input and padding control.

```sh
export WORKDIR="$PWD/.work"
export OPENBLAS_NUM_THREADS=1
python3 -m pip install -r tools/requirements.txt numpy==2.5.5 Pillow==13.0.0 tqdm PyYAML
tools/build-planner.sh
tools/vision/build.sh
python3 tools/vision/prepare.py --source-only --download
v="$WORKDIR/vision"
"$v/convert" "$v/qwen.gguf" "$v/pad.gguf" pad
"$v/convert" "$v/qwen.gguf" "$v/q8.gguf" q8
python3 tools/vision/verify.py
sha256sum "$v/q8.gguf"
```

The released file has SHA-256 `84d7ea5a31ad9db1295e4d0a3034d199c35f0c883f88948f96d4a127d2d1399c`. The conversion tool refuses to overwrite an existing output.

### Exact build used for the published file

The release used the official [b13638 Linux x86-64 libraries](https://github.com/ggml-org/llama.cpp/releases/tag/b13638), built at `cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4`. The project's [pinned source](https://github.com/ggml-org/llama.cpp/tree/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098) has identical public headers for llama, GGML, the backend loader, GGUF and mtmd. We checked the quantizer and GGUF writer sources too. The default source build can select different CPU optimizations. To use the original libraries, run this before `tools/vision/build.sh` and keep the environment for the following commands. The last line selects the backend used in our run. Use a compatible CPU.

```sh
curl -fL https://github.com/ggml-org/llama.cpp/releases/download/b13638/llama-b13638-bin-ubuntu-x64.tar.gz -o "$WORKDIR/llama.tar.gz"
echo "62c807f09f4450e346cbd288115e13950ff49f4ff8ad6bf86650ed4eb7aa09e4  $WORKDIR/llama.tar.gz" | sha256sum -c -
tar -xzf "$WORKDIR/llama.tar.gz" -C "$WORKDIR"
export LLAMA_LIB_DIR="$WORKDIR/llama-b13638"
export LD_LIBRARY_PATH="$LLAMA_LIB_DIR"
export GGML_BACKEND_PATH="$LLAMA_LIB_DIR/libggml-cpu-haswell.so"
```

## Reproduce the image comparison

The full exercise uses about 5 GB of physical disk space and needs sparse file support. The text files have a much larger logical size. Use them only for the header check in this experiment. They contain no usable language weights.

```sh
python3 tools/vision/prepare.py --download
"$v/convert" "$v/qwen.gguf" "$v/q5.gguf" q5
"$v/convert" "$v/qwen.gguf" "$v/q4.gguf" q4
python3 tools/vision/evaluate.py --text "$v"/headers-only/*00001*.gguf
```

For the three-image launch check, pass `--pilot` to `evaluate.py`. It only needs the original files, padding control and Q8_0 conversion. Its nine rows are in [the pilot CSV](../../data/qwen4-vision-pilot.csv).

The full comparison starts with the scanned page, cat and camera images. It then uses seven more native-size examples and two larger inputs. These are sample images from [scikit-image 0.26.0](https://scikit-image.org/docs/stable/api/skimage.data.html). See that project for image credits and terms. The evaluation reads image bytes directly from the verified source archive. The last two inputs use centred Lanczos crops at 1,024 × 1,024 and 1,152 × 960 pixels. All cases use the same llama.cpp defaults for image preprocessing, two CPU threads and Flash Attention. These examples form a small diagnostic set.

The experimental Q5 and Q4 recipes pair Q5_0 or Q4_0 attention and up projections with Q5_K or Q4_K down projections. Both retain Q8_0 in the merger. The public download uses only the Q8 recipe. The result file is `$WORKDIR/vision/features.csv`. The runner checksums intermediate outputs to support resuming.

## Inspect each image token

[Open the interactive comparison](https://paul-cch.github.io/which-gguf/qwen4-vision/). The [complete feature table](../../data/qwen4-vision-features.csv) covers 12 images, five alternatives and 3,992 paired positions per alternative. The padded BF16 control matched the original byte for byte on every image. For each of the two Q8 files, the smallest cosine similarity anywhere in the sample occurs on the astronaut image at row 23, column 32, counting from one.

Run `python3 tools/vision/results.py` from the repository root to recompute the summary without downloading any weights. To recreate the map assets after the full encoder run, use `python3 tools/vision/maps.py` with the same `WORKDIR`. This checks the source, projector and output digests and verifies the means and minima against the tracked CSV. Map cells store cosine similarities rounded to eight decimals. The measured vectors themselves are unnecessary for viewing the map.

In [b13638](https://github.com/ggml-org/llama.cpp/blob/b13638/tools/mtmd/mtmd-subcontext.cpp#L1782-L1810), the vision encoder traverses 2 by 2 groups of 16-pixel patches in row-major order. The [merger](https://github.com/ggml-org/llama.cpp/blob/b13638/tools/mtmd/models/qwen3vl.cpp#L159-L174) projects each group to one output vector. The map uses only images whose dimensions align to that grid. The position identifies a vector after self-attention. It cannot identify which input pixels caused the change.

The [scikit-image examples](https://github.com/scikit-image/scikit-image/blob/v0.26.0/src/skimage/data/_fetchers.py) include NASA’s public-domain portrait of Eileen Collins, the Hubble eXtreme Deep Field (NASA, ESA and the XDF team), and Lav Varshney’s CC0 camera photograph. The WebP previews are resized from the evaluated inputs. No endorsement is implied.

## Reproduce the vision memory plans

```sh
"$v/plan" "$v/q8.gguf" 0
"$v/plan" "$v/q8.gguf" 1024
python3 tools/vision/collect_projectors.py
```

[plan.cpp](plan.cpp) calls `mtmd_get_memory_usage` twice on CPU. With warm-up disabled the plan gives the weight buffers. Enabling warm-up includes work and output buffers. A cap of zero keeps the default. The [collector](collect_projectors.py) tries 256, 512, 1,024 and 2,048 image tokens and keeps overrides that the planner reports back. It checks files listed with the text models in the original snapshot, using temporary sparse files reconstructed from their headers. The library version and backend can affect all three components. Its estimates exclude the text model, and a cap does not predict the number of tokens a particular image will use.

### Pair the text and image plans

[Open the calculator](https://paulccg-which-gguf.static.hf.space/vision.html) · [Download the combined table](https://huggingface.co/datasets/paulccg/which-gguf/resolve/v1.4.0/data/vision_plans.parquet) · [Column definitions](../../hub/dataset.md#image-input)

Use the original snapshot, its pinned text planner, the Q8_0 file built above, and the outputs of `collect_projectors.py`. The following steps need the text and projector headers. The [collector](../collect.py) can reuse its local cache. Use the same library selection as in the conversion for the vision programs. Clear the override in the subshell for the original text planner.

```sh
python3 tools/vision/check_widths.py
(unset LD_LIBRARY_PATH GGML_BACKEND_PATH && python3 tools/vision/text_contexts.py)
python3 tools/vision/export.py
node --test tests/vision.test.js
python3 -m unittest discover -s tests -p test_vision.py
```

1. [check_widths.py](check_widths.py) loads the metadata for each distinct set of text shards and each vision file. [width.cpp](width.cpp) compares the input width from `llama_model_n_embd_inp` with the output width from `n_mmproj_embd`. These can include multiple stacked features per token. We require matching widths, the same parent repository and the same revision. Two additional pairings for Unsloth Qwen4-35B-A3B use pinned Q8_0 files from ggml-org and Which GGUF? with the same base model. The [ChartQA test](chartqa.md) uses exactly these two pairings and Unsloth BF16.
2. [text_contexts.py](text_contexts.py) rechecks the default text allocations on all 188 affected Gemma builds. For vision encoders with non-causal attention, all image tokens must fit in one microbatch. The [server implementation](https://github.com/ggml-org/llama.cpp/blob/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098/tools/server/server-context.cpp#L1509) can reduce the image budget when the microbatch is too small. We replan at 512 tokens for Gemma 3 and at 512, 1,024 and 2,048 for the affected Gemma 4 builds. These 9,558 additional measurements include context and compute allocations for each batch setting.
3. [export.py](export.py) keeps the measured settings in the vision table. The picker restricts Gemma 4 to at most 1,120 tokens, Inkling 2 and Muse Glimmer to at most 4,096, and other overrides to the reported default. For non-causal encoders it selects the smallest tested microbatch that covers the image limit. Fixed-size Gemma 3 uses 512. Other models keep the original 128-token microbatch.
4. Each of the 234,984 combined plans sums text weights, adjusted context, adjusted compute and total projector memory. Subtract the original text-only plan to find the full extra cost. Planned memory can differ from peak resident usage. The data cover one sequence and one image at a time. Image tokens share the text context. The picker does not measure video, multiple images, audio streams, offloading or task performance.
