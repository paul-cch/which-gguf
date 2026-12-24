# Reproduce the Engram checks

Use the [same Linux setup as the conversion](README.md#reproduce-the-conversion) and the official [b13638 Linux x64 build](https://github.com/ggml-org/llama.cpp/releases/tag/b13638). These instructions use a CPU with AVX2. Keep the executable, libraries and CPU backend from the same package. Set `LLAMA_LIB_DIR` to its extracted binary directory. Python 3.12 needs NumPy, Requests and the pinned llama.cpp `gguf-py` package.

```bash
export LD_LIBRARY_PATH="$LLAMA_LIB_DIR"
export GGML_BACKEND_PATH="$LLAMA_LIB_DIR/libggml-cpu-haswell.so"
export PYTHONPATH="$WORKDIR/llama.cpp/gguf-py"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
t=tools/deepseek
p="$WORKDIR/deep"
mkdir -p "$p"
bash "$t/build-server.sh"
bash "$t/build-lookup.sh"
python3 "$t/test_paired.py"
```

## Check download sizes and CPU memory

You can do this without the model weights or the 43 GB conversion. The [manifest](manifest.json) records the Hub revision, filenames, byte counts, LFS checksums and header checksums. The [planner](plans.py) reads up to 5.8 MB per file, usually much less. It reuses matching headers and creates temporary sparse files with the original lengths. Use a filesystem that supports large sparse files. **Never run inference on these placeholders.**

```bash
python3 "$t/plans.py" "$LLAMA_LIB_DIR/llama-fit-params" \
  "$p/heads" "$p/original.csv"
python3 "$t/server_plans.py" "$p/server-plan" "$p/heads" \
  "$p/original.csv" "$p/original-checked.csv"
```

For each of 11 named builds, omit its numbered table shard. Pair the remaining headers with each of five standalone tables. The MXFP8 table is [incompatible with stock llama.cpp](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/blob/d84dcdef7b153330554f89c54070152486b12b8f/engram/README.md#mxfp8-note). Its other eight parts match Q8_0 and BF16 exactly, so the users of those three builds have the same choices once they replace the table.

The sweep runs eight context lengths from 8,192 to 1,048,576 tokens, three cache types with matching K and V, batch 512, microbatch 128, Flash Attention on, CPU only and weight repacking off. For each of the ten compatible bundled layouts it also checks the numbered version against the standalone version at 8,192 tokens with F16 and 1,048,576 tokens with Q4_0.

* The `*_mib` columns come from `llama-fit-params --fit-print on` with two threads. The [upstream utility](https://github.com/ggml-org/llama.cpp/blob/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098/common/fit.cpp#L1262-L1265) rounds each number down separately. `total_mib` adds those integers.
* The [server planner](server.cpp) uses the same [split loader](https://github.com/ggml-org/llama.cpp/blob/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098/common/common.cpp#L2250-L2260) as `-m FIRST --ple TABLE`. It uses four threads and one output position for [a single chat slot](https://github.com/ggml-org/llama.cpp/blob/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098/tools/server/server-context.cpp#L50-L70) with no draft. `total_bytes` adds its exact model, context and compute allocations. The check compares model and context sizes to the utility at whole MiB precision. Different output limits can change compute allocations.
* `lazy_bytes` is the model’s memory-mapped lookup table including alignment. The model allocation already includes it. The OS decides how many pages to keep in RAM. Allow headroom for the OS, other applications, runtime and loaded files. The plans cannot predict disk activity, peak physical memory or speed.

## Verify the rows and projections

Start with the [predeclared sample and conversion](README.md#tests-specified-before-full-conversion). This stage requires the finished table, `conversion.json`, `sample.bin` and `positions.bin` from that run. Use the same `libggml-base.so` for conversion and validation.

```bash
python3 "$t/weights.py" "$p/projections.bf16"
python3 "$t/audit.py" "$p/result" "$p/positions.bin" "$p/lookup" \
  "$LLAMA_LIB_DIR/libggml-base.so" "$p/result/audit.json"
python3 "$t/project.py" "$p/result" "$p/positions.bin" "$p/projections.bf16" \
  "$LLAMA_LIB_DIR/libggml-base.so" "$p/result/audit.json" "$p/result/projection.json"
```

1. [weights.py](weights.py) checks the GGUF header of part 9, then reads two separate 314,572,800-byte ranges. An 81,920-byte gate tensor sits between the two BF16 matrices. The two ranges exclude it. The script checks the SHA-256 of their concatenation.
2. [audit.py](audit.py) checks the complete table hash and all 316,912 sampled rows against the file, the [independent least-squares calculation](reference.py) and [GGML’s CPU lookup](lookup.cpp). The CPU lookup also runs on a separate set of seeded row IDs and both ends of the file. The report separates the error over distinct rows from the error weighted by how often a row occurs in the text.
3. [project.py](project.py) compares the original MXFP8 rows, stock PTQ1_0 and this encoder in one float32 matrix multiplication per tile. The first 20,480 columns are keys and the remaining 5,120 are values, following [build_engram](https://github.com/ggml-org/llama.cpp/blob/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098/src/models/deepseek41.cpp#L540-L572). The pooled relative RMSE uses all squared errors and all reference squares. The pooled median uses individual cosines across both layers. The two layers are not independent samples of text.

Run the paired plans again with the actual PTQ1_0 file. The original model shards are still header fixtures.

```bash
table="$p/result/DeepSeek-V4.1-Flash-1214-Engram-PTQ1_0.gguf_file"
python3 "$t/plans.py" "$LLAMA_LIB_DIR/llama-fit-params" \
  "$p/heads" "$p/converted.csv" --ptq "$table"
python3 "$t/server_plans.py" "$p/server-plan" "$p/heads" \
  "$p/converted.csv" "$p/converted-checked.csv" --ptq "$table"
```

The scripts keep input rows and intermediate values local. Give each run fresh output filenames. Model-derived files carry the [original MIT license](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/LICENSE).

## Rebuild the calculator

From the repository root, use the commands below to check the published grid and rebuild the offline calculator without downloading weights. The 1,320 plans for five Unsloth tables and 264 plans for the [PTQ1_0 conversion](ptq.json) share one context and compute profile. To regenerate the data after running both sweeps, use `python3 "$t/export_plans.py" "$p/original-checked.csv" --ptq "$p/converted-checked.csv" --write`.

```bash
python3 "$t/export_plans.py"
node "$t/check.cjs"
python3 "$t/offline.py" "$p/deepseek-1214.html"
```

[check.cjs](check.cjs) tests all 3,168 links for fresh and existing downloads, including the files in the checksum list and the parameters sent to llama.cpp. It tests disk limits at the exact byte count and one byte short. The [offline app](https://huggingface.co/spaces/paulccg/deepseek-v4-1-flash-gguf) does no inference and sends no local information to a server.

## Recover a stopped conversion on Linux

This step applies only to a paired conversion that exited cleanly between complete chunks. First confirm that the original process has finished and both the output and sample are incomplete. Keep the original program, positions, journal and partial files. The [recovery tool](recover.py) checks the source and output against each recorded checkpoint, compares every sample record and re-encodes any uncheckpointed tail to check its bytes. It reserves the remaining space with `fallocate --keep-size` before appending. The HTTP option transfers the source prefix again to compute the full input digest. A local file avoids that extra transfer.

```bash
python3 "$t/recover.py" "$p/encode" "$p/result" "$p/positions.bin" \
  --local ./DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file
```

The first conversion stopped at a free-space check after 155,189,248 rows. The last journal entry covered 151,126,016 rows. Recovery keeps that journal and reports the verified prefix separately. It refuses to overwrite an existing recovery journal or final file.
