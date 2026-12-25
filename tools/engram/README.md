# Shrinking Qwen4’s n-gram table

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) looks up rows in a large embedding table using sequences of recent tokens. Each of the 160,003,584 rows has 128 values. In [Unsloth’s two-part GGUFs](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad), this one tensor takes up the entire second file. The 15 smallest builds all use the same 10.73 GiB IQ4_NL table.

Can we keep the first file unchanged and fit the second in half the space? This experiment uses two standard llama.cpp formats with different scale selection. It starts with the original [BF16 table](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/3260a77d6f04ad2a5b227b1915b6a1d148140fad/engram/Qwen4-35B-A3B-engram-BF16.gguf_file). The n-gram hash, table dimensions, token order and text weights stay fixed.

| Encoding | Bytes per row | Complete table | Complete download with UD-Q3_K_XL |
|---|---:|---:|---:|
| IQ4_NL, original | 72 | 10.73 GiB | 28.76 GiB |
| Fitted Q2_0 | 36 | 5.36 GiB | 23.40 GiB |
| Fitted PTQ1_0 | 28 | 4.17 GiB | 22.20 GiB |

All sizes include the headers. The 18.03 GiB first file is common to all three. These are storage sizes. With memory mapping, llama.cpp can read the table on demand. A smaller file saves disk space and transfer time. The change in peak RAM depends on the pages accessed, the backend and the rest of the system.

For the smaller UD-IQ2_XXS first file, [compare four tables in the browser](https://paul-cch.github.io/which-gguf/qwen4-ple/) or [check memory with your own llama.cpp build](ple.md) without downloading any weights.

## Results on 4,096 paired predictions

[Choose a table and get a command](https://paul-cch.github.io/which-gguf/qwen4-engram/) · [Get the GGUFs](https://huggingface.co/paulccg/Qwen4-35B-A3B-Engram-GGUF)

| Table | Perplexity | Changed top choices | Correct top choices | Mean forward KL, nats |
| --- | ---: | ---: | ---: | ---: |
| IQ4_NL | 7.268 | 0 | 2,303 | 0 |
| Q2_0 | 7.402 | 398 | 2,314 | 0.0677 |
| PTQ1_0 | 7.426 | 445 | 2,293 | 0.0799 |

Each smaller table raised loss in 12 of 16 windows. Perplexity increased by 1.84% for Q2_0 and 2.17% for PTQ1_0. Correct top choices count only the highest-ranked token. Perplexity also reflects the probability assigned to the true next token.

Run `python3 tools/engram/report.py` from the repository root to regenerate the [summary](../../docs/qwen4-engram/results.json) and [CPU estimates](../../data/engram-plans.csv) from [the per-window scores](../../data/engram-q3.csv) and [runtime checks](../../data/engram-runtime.json). The short chat checks used 2K context. We also verified PTQ1_0 with no numbered second file beside the first.

## Why change the scale?

For these two types, the [upstream reference encoders](https://github.com/ggml-org/llama.cpp/blob/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098/ggml/src/ggml-quants.c) choose the largest absolute input as the scale. In a block with one outlier that can round many ordinary values to zero. It also leaves a level unused in the Q2_0 codebook, which stores the integers −1, 0, 1 and 2 multiplied by a scale.

[encode.cpp](encode.cpp) chooses the scale that minimizes the sum of squared errors over a block. For a fixed integer vector `c` and input `x`, the best unconstrained scale is `dot(x,c) / dot(c,c)` for a nonzero vector. The corresponding reduction in squared error is `dot(x,c)² / dot(c,c)`. The all-zero vector has reduction zero.

1. For a positive Q2_0 scale, start with all 64 integers at zero and decrease the scale. Each value takes a first step at twice its absolute magnitude. Positive values can take a second step at two thirds of their magnitude. Merge these two sorted lists of thresholds. Each step adds the absolute value to the dot product and either 1 or 3 to the squared norm.
2. Repeat for the other sign, so negative outliers can use the second level instead. Keep the assignment with the largest reduction. This covers the nearest code vectors at all scales. A candidate whose least-squares scale would change its assignment cannot beat the global optimum, because reassignment can only improve its error.
3. For PTQ1_0 the 128 values in each row share a scale. The levels are −1, 0 and 1. Sort by magnitude and test every possible number of nonzero values.
4. Round the selected scale to FP16 and choose the nearest codes again. A tie goes toward zero. Optimality applies to the continuous scale before rounding. This minimizes weight reconstruction error. It does not optimize the model’s predictions.

## Verify the conversion

Use Python 3.12 and the Linux x86-64 CPU build from [the project instructions](../../README.md#reproduce). The download option streams 40.96 GB and writes about 10.25 GB to a private working directory. To use a local source instead, supply `--source /path/to/the/BF16.gguf_file`. Read the [license](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/LICENSE) first.

```sh
umask 077
export WORKDIR="$PWD/.work"
export OPENBLAS_NUM_THREADS=1
python3 -m pip install -r tools/requirements.txt numpy==2.5.5
tools/engram/build.sh
python3 tools/engram/verify.py --self-test
python3 tools/engram/convert.py --download
python3 tools/engram/verify.py
python3 tools/engram/package.py
```

[convert.py](convert.py) checks the source SHA-256, input header and output lengths. It saves checksums for 131,072-row chunks. If interrupted, the same command can reuse completed chunks after rereading the source and verifying both outputs. A partial HTTP transfer resumes at a complete chunk boundary.

The encoder uses ggml to decode every block, checks every reconstructed value against the selected levels and records the total squared error relative to BF16. [verify.py](verify.py) independently decodes a systematic sample starting at row 0 and continuing every 4,096 rows. It checks all 39,064 sampled rows against ggml, tests their squared error against a separate NumPy sweep and compares against both unmodified reference codecs. It reports overall relative RMSE as the square root of the total squared error divided by total squared BF16 magnitude, plus per-row error and cosine statistics. Zero-norm pairs are excluded from cosine means and counted separately. Sampling by stride could miss regular structure.

[package.py](package.py) exposes the Q2_0 file as shard two. The first UD-Q3_K_XL file contains 911 tensors, with one more in the table. The original two-shard headers both declare 912 tensors. The standalone BF16 file declares 882. To match the complete pair, the packager sets `split.no` to 1, `split.count` to 2 and `split.tensors.count` to 912. Only offsets 44, 69 and 102 change in the standalone Q2_0 file. The 5,760,129,024-byte table payload stays identical. Pass `--dest DIRECTORY` to write the extra 5.76 GB file. The first shard is an unmodified copy of Unsloth’s `UD-Q3_K_XL` first shard with a matching filename prefix. The standalone PTQ1_0 file uses `--ple`, as described in the [upstream guide](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/3260a77d6f04ad2a5b227b1915b6a1d148140fad/engram/README.md).

## Paired prediction experiment

The protocol below fixes the model, sample, scoring and comparisons before inference. The question is how much predictions change when only the table changes.

1. Use the complete Unsloth UD-Q3_K_XL text model at revision `3260a77d6f04ad2a5b227b1915b6a1d148140fad`. Compare its own IQ4_NL table with fitted Q2_0 and PTQ1_0. Use the same first shard throughout. [predict.cpp](predict.cpp) checks the active lazy tensor size on each run and the expected 56,376,690,560 tensor entries including the table.
2. Use [llama.cpp b13638](https://github.com/ggml-org/llama.cpp/releases/tag/b13638), Linux x86-64, CPU, four threads, no weight repacking, lazy loading on auto, Flash Attention, F16 cache, one sequence, 2,048 context tokens, batches of 512 and microbatches of 128. Make a fresh context for each window.
3. Tokenize the raw WikiText-2 test split as plain text with no special tokens added or parsed. For window `i` from 0 to 15 start at `floor(i × token_count / 16)`. Take 512 tokens, allowing for a beginning-of-sequence token if required. Score every next token after prefixes of length 256 through 511 inclusive. Supply the actual preceding tokens throughout. This gives 4,096 predictions per condition.
4. Check identical token IDs across conditions. Use float32 logits and float64 log-softmax. Compute mean forward KL divergence in nats over the full vocabulary from the original IQ4_NL distribution to each alternative. Report the fraction of top choices that change, the change in mean loss on the observed next tokens and the perplexity ratio obtained by exponentiating that change. Show paired results by window. The optional time column covers model processing and synchronization for each batch, excluding model load, new context creation and disk writes. Run order and file caching can affect it.
5. The original model already has quantized weights. A change in the most probable token is not necessarily a mistake. This small, English-language check cannot establish general task quality, independence from training data, long-context performance or results on a different quantization.

### Reproduce the prediction experiment

Place the two original UD-Q3_K_XL shards and `wiki.test.raw` in `$inputs`. The [data source and hashes](../cache_study/inputs.py) identify the exact WikiText-2 archive. The script checksums everything and retains only aggregate rows in `predictions.csv`. Allow at least 11 GiB of private scratch space beyond the weights. Logs, partial predictions and input text must stay in the private folder.

Use the [official Linux release and matching headers](../vision/README.md#exact-build-used-for-the-published-file). Set `LLAMA_LIB_DIR` to the extracted library directory. The Linux release loads its CPU backend dynamically. The example uses its Haswell build on an AVX2, FMA and F16C CPU. Select the corresponding library for your processor.

```sh
export LD_LIBRARY_PATH="$LLAMA_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export GGML_BACKEND_PATH="$LLAMA_LIB_DIR/libggml-cpu-haswell.so"
tools/engram/build-predict.sh
python3 tools/engram/check_scores.py
n="$WORKDIR/ngram"
q2="$n/Qwen4-35B-A3B-Engram-Q2_0.gguf"
ptq="$n/Qwen4-35B-A3B-Engram-PTQ1_0.gguf"
python3 tools/engram/quality.py --files "$inputs" --predict "$n/predict" --private "$n/private" \
    --q2 "$q2" --ptq "$ptq" --q2-sha256 "$(sha256sum "$q2" | cut -d' ' -f1)" \
    --ptq-sha256 "$(sha256sum "$ptq" | cut -d' ' -f1)"
```

The packaged second shard can also serve as `--q2` with its corresponding digest. The runner supplies the extra file using the same multiple-file loader as `--ple`. No original shards need to be renamed or overwritten.

WikiText-2 comes from Wikipedia contributors via Merity, Xiong, Bradbury and Socher, [Pointer Sentinel Mixture Models](https://arxiv.org/abs/1609.07843). See [WikiText](https://huggingface.co/datasets/Salesforce/wikitext) and the [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) and GFDL terms. The evaluation publishes only measurements and hashes.

## Smaller first file, separate comparison

The UD-IQ2_XXS first shard is 11,876,524,128 bytes. Packaging PTQ1_0 as its matching numbered second shard brings the total to 16,356,624,672 bytes (15.23 GiB). This is a **storage figure**. The first shard has 911 tensors, one more in the table, just like UD-Q3_K_XL. The table’s 192-byte header changes at offsets 44, 69 and 102 to match the pair. The encoded values do not change.

Before inference, we fixed the following comparison. Use the same CPU build, settings, WikiText-2 test split and 16 × 256 prediction positions as above. Keep the Unsloth UD-IQ2_XXS first shard identical and change only the second file from the original IQ4_NL to the fitted PTQ1_0. Have llama.cpp discover the numbered second file in both cases. Verify the input, table and token hashes, report the same metrics, and keep the two comparisons separate. Only compare across first-file formats after verifying identical token samples. A short arithmetic prompt checks that chat runs. Peak resident memory for a single process excludes the OS and other apps.

Use a separate directory for each pair. With the original UD-IQ2_XXS files and the same corpus in `$inputs`, and the two fitted tables from the conversion above, run these additional commands on Linux.

```sh
n="$WORKDIR/ngram"
mkdir -p "$n/compact"
python3 tools/engram/package.py --quant UD-IQ2_XXS --dest "$n/compact"
cp --reflink=auto "$inputs/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf" \
   "$n/compact/Qwen4-35B-A3B-Engram-UD-IQ2_XXS-00001-of-00002.gguf"
python3 tools/engram/iq2.py --files "$inputs" --predict "$n/predict" \
   --compact "$n/compact" --private "$n/iq2-scores"
```

The runner uses [the same prediction code](predict.cpp) and [loss calculations](quality.py). Allow 10 GiB of free space for temporary logits in addition to the model files.

## Results for the IQ2 pair

With the original IQ4_NL second file, the model chose the next token correctly 2,320 times out of 4,096. With PTQ1_0 it got 2,293 right. The swap changed 378 top choices. Mean loss rose on 10 of 16 passages, perplexity rose from 7.037 to 7.200 and mean KL divergence was 0.0594 nats. The original 21.79 GiB pair shrank to 15.23 GiB.

The runner used both complete pairs on a Linux x86-64 CPU. The 16 input hashes also match the Q3 comparison. Replacing the same table with Q3 cost 10 correct choices. The IQ2 reference happened to score better than the Q3 reference on these passages. This small, fixed sample measures the effect of replacing one file and gives little basis for ranking different first files.

The [chat and allocation record](../../data/engram-iq2-runtime.json) includes the command flags, file hashes, predictor protocol and peak resident memory. The 2K F16 chat peaked at 11.45 GiB on a 24 GiB machine. The allocation estimate was 15.01 GiB. Additional rows can enter memory as the prompt changes. A machine with 16 GiB total needs to fit the operating system and other software too.

Run `python3 tools/engram/report.py` from the repository root to verify the two comparisons and regenerate the [IQ2 summary](../../docs/qwen4-engram/iq2.json), [Q3 summary](../../docs/qwen4-engram/results.json) and memory tables. The report checks token identity across first files, program hashes, chat settings, both table checksums and the complete 18-setting grid for each tested pair.

[32 IQ2 measurements](../../data/engram-iq2.csv) · [18 IQ2 plans](../../data/engram-iq2-plans.csv) · [Model and commands](https://huggingface.co/paulccg/Qwen4-35B-A3B-Engram-GGUF) · [Compare the pairs](https://paul-cch.github.io/which-gguf/qwen4-engram/)
