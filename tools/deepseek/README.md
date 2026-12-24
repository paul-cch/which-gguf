# Can a 43 GB table replace DeepSeek V4.1 Flash’s 209 GB lookup file?

[DeepSeek V4.1 Flash 1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) looks up short token sequences in a table with 768,022,850 rows of 256 numbers. The [Unsloth distribution](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/d84dcdef7b153330554f89c54070152486b12b8f/engram) stores this table separately. You can try another encoding with `--ple` in llama.cpp while keeping the main weights.

This experiment targets the **1214** release. The [converted table](https://huggingface.co/paulccg/DeepSeek-V4.1-Flash-1214-Engram-PTQ1_0-GGUF) stores each row in two 28-byte PTQ1_0 blocks. It occupies 43,009,279,792 bytes, including the header. Smaller files use less disk space. Operating systems can read this table on demand, so the file size alone cannot tell you how much physical memory it needs.

## Results

A fresh Unsloth UD-Q4_K_XL download falls from **506.85 to 340.96 GB** with this replacement. Keep part 9, omit part 8 and load the separate file with `--ple`. [Choose a build](https://paul-cch.github.io/which-gguf/deepseek-v4-1-flash/#build=UD-Q4_K_XL&table=PTQ1_0&ctx=32768&kv=f16&have=0) to see the file list and commands.

We checked the complete [input and output hashes](../../data/deepseek-1214-conversion.json). The relative root mean square error across all 768,022,850 rows was 0.43280, compared with decoded MXFP8. On [393,216 text lookups](../../data/deepseek-1214-audit.json), the new encoder gave 0.43278 and the reference encoder gave 0.76739. Both encoders use the same PTQ1_0 layout.

After the [key and value projections](../../data/deepseek-1214-projection.json), the change depended on the layer. The new encoder reduced pooled value error from 0.73574 to 0.41811. Key error fell from 0.22154 to 0.21209 overall but rose from 0.20728 to 0.20834 in layer 14. These measurements stop before the gate. They can’t predict which table will give a better answer.

[Original protocol](https://github.com/paul-cch/which-gguf/blob/9d026b775d18858044352a1e132cf05a949aa4ce/tools/deepseek/README.md) · [Reproduce the checks](replay.md) · [Download all 1,584 plans](../../data/deepseek-1214.csv)

## Pilot before the full run

The first 8,192 rows of the MXFP8 table decoded to exactly the same 2,097,152 numbers as the BF16 download. On this prefix the [encoder](encode.cpp) gave a relative root mean square error of 0.43263. The reference PTQ1_0 encoder in llama.cpp b13638 gave 0.76815. Both use the same space. These pilot rows come from the start of the table and may be unrepresentative.

The new encoder uses a separate scale for each 128 values. With a fixed nonnegative scale, the nearest nonzero codes preserve the signs of the largest magnitudes. If exactly `k` codes are nonzero, the least-squares scale is the mean of their magnitudes. The encoder groups ties and checks the neighboring FP16 scales for each cutoff. After selecting a scale, it assigns every value to its nearest level, breaking ties toward zero. It checks every packed block against llama.cpp’s decoder. The [independent NumPy check](reference.py) sorts all 128 magnitudes and evaluates every count, including zero.

## Tests specified before full conversion

1. **File integrity and reconstruction.** Stream Unsloth’s 202,758,032,592-byte MXFP8 file once. Match its full SHA-256, verify every decoded PTQ1_0 block and read the complete output back. Report the square root of total squared error divided by total squared reference magnitude. Check that the output works with the pinned CPU lookup operation and test the memory planner with real GGUF headers. Main weights are outside this run.
2. **Lookups for real text.** Use the first 8,192 tokens from the first 81,920 bytes of [WikiText-2 raw test](https://huggingface.co/datasets/ggml-org/ci/tree/927b3642933080f1b0e811e2f916e14c292992f9). Tokenize once without BOS or escape processing with b13638’s `llama-tokenize` and Unsloth’s UD-IQ1_S vocabulary. Use one continuous history. Implement the [upstream lookup rule](https://github.com/ggml-org/llama.cpp/blob/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098/src/models/deepseek41.cpp#L242-L280) for eight heads each for token pairs, triples and quadruples. The two layers give 393,216 lookups, including 316,912 distinct rows. Retain the input and encoded bytes of those rows for independent checks. Verify the optimum on every sampled block. Compare with the stock b13638 PTQ1_0 encoder on the same input.
3. **Effect on the next projection.** Gather all 24 rows per token at each of layers 1 and 14. Keep repeated lookups. Apply the same BF16 `engram_kv.weight` matrices from the [Q8_0 release](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/d84dcdef7b153330554f89c54070152486b12b8f/Q8_0) to the decoded source, stock PTQ1_0 and proposed PTQ1_0 rows in float32. Report relative RMSE and the median cosine similarity of the per-token vectors separately for the 20,480 key values and 5,120 value entries. The reference is the output for the original MXFP8 rows. Use all positions with nonzero norms for cosine and report any exclusions.

The test ends before the gate mixes the result into the hidden state. It cannot establish how the full model answers questions, whether it retains rare facts or how fast it runs. A small reduction in reconstruction error alone would be insufficient evidence to recommend replacing a working table.

## Reproduce the conversion

Use Linux with a little-endian CPU, Python 3.12, Requests, NumPy and the [pinned llama.cpp build](../../README.md#reproduce). The encoder needs the b13638 headers and `libggml-base`. Keep at least 47 GB free. The local input option assumes you already have the original **standalone** MXFP8 file. A numbered model shard has different metadata.

```sh
export WORKDIR="$PWD/.work"
export LLAMA_LIB_DIR="$WORKDIR/build/bin"
export LD_LIBRARY_PATH="$LLAMA_LIB_DIR"
t=tools/deepseek
p="$WORKDIR/deep"
"$t/build.sh"
python3 "$t/test_convert.py"
python3 "$t/convert.py" "$p/encode" "$p/result" --local ./DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file
```

Use `--download` in place of `--local …` to transfer 202.76 GB directly from the pinned revision without saving that input. Use a new output directory. Network interruptions can resume within the running process. A failed process leaves a partial file for inspection. The tool only names the final file after the source and output checks pass.

For the paired test, provide the original UD-IQ1_S files or sparse copies with intact headers, the [raw text file](../cache_study/README.md#reproduce) and the `gguf-py` module from the pinned llama.cpp tree. Run this step before conversion and add `--positions "$p/positions.bin"` to the conversion command.

```sh
export PYTHONPATH="$WORKDIR/llama.cpp/gguf-py"
python3 "$t/positions.py" "$LLAMA_LIB_DIR/llama-tokenize" \
  ./UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf \
  "$WORKDIR/cache-study/wiki.test.raw" "$p/positions.bin"
```

The input, result and sampled rows are model data under the [DeepSeek MIT license](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/LICENSE). The source is Unsloth’s MXFP8 export. Its tensor type 43 has a different layout from the F8_E4M3 type 43 in stock llama.cpp. Do not pass that MXFP8 input to the stock loader.
