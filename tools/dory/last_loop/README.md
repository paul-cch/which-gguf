# A 2.49 GB Dory 2.0 GGUF with last-loop caching

[Get the model](https://huggingface.co/paulccg/Nemotron-Dory2.0-4B-Last-Loop-GGUF) · [Plan memory](https://huggingface.co/spaces/paulccg/nemotron-dory2-gguf) · [Check the numbers](../../../data/dory-last-loop/) · [Short-text test](perplexity.md)

This [NVIDIA Dory 2.0](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) conversion keeps four loops. It saves only the last pass through the repeating attention layers. With four loops and a 128K window, that saves 4.5 GiB of F16 key and value buffers on the same weights. Reusing the cache changes the computation. Try both settings on your own prompts.

If you already have Dory, try this argument with [the fork NVIDIA recommends](https://github.com/shan18/llama.cpp/tree/c7a2009584dce855eb7dece379010e89f1ceb521) before you download a new file.

```sh
--override-kv 'dory2.num_loops=int:4,dory2.recurrent_kv_cache_mode=str:last_loop'
```

Our file uses those settings by default. Change `last_loop` to `per_loop` for a separate cache per pass. The [Linux kit](../linux.md) includes the compatible server. Its `chat.sh` convenience script explicitly chooses two loops and separate caches. Run the server directly to keep the file defaults.

## What changes in the download

1. [header.cpp](header.cpp) preserves all 774 tensor names and shapes, the four-loop count, chat template and tokenizer. It sets `dory2.recurrent_kv_cache_mode` to `last_loop`, updates the name and file type, and adds the license, source description and converter credit.
2. The 306 F32 tensors stay byte-identical. Of 468 BF16 matrices, 281 use Q8_0 for loop parameters and selected state-space weights. The output head and 34 query and key matrices use Q5_K. The other 152 matrices use Q4_K. This mix differs from other files labelled Q4_K_M.
3. [common.py](common.py) reads three [pinned importance matrices](imatrices.json). For each input channel we divide its sum of squared activations by its observation count. For calibration we normalize each vector to mean one, average [roman220220’s four-loop](https://huggingface.co/roman220220/Dory2.0-4B-GGUF-jang-imatrix) and [NetProjects’ two-loop](https://huggingface.co/netprojects/Nemotron-Labs-Dory2.0-4B-GGUF) vectors with equal weights, then apply a floor of 0.000001. GGML uses these vectors for 185 Q4_K and Q5_K matrices. The embedding and output matrices lack calibration data. Q8_0 uses no importance weights.
4. [rows.cpp](rows.cpp) encodes at most 256 rows at once and measures the decoded values against the original. The [SuperBolt Labs three-loop statistics](https://huggingface.co/superbolt-labs/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16-GGUF) weight a separate error measurement on 308 matrices. They never enter the encoder. Calibration texts may overlap.

[The audit](../../../data/dory-last-loop/audit.json) checked all tensor digests and compared GGML and NumPy on 12,382 sampled rows after reopening the file. The largest absolute difference between the two decoders on those rows was zero. The relative L2 reconstruction error against BF16 was 7.05% on the 468 matrices. Using the three-loop weights on the 308 covered matrices gave 4.37%. The two values cover different sets of weights. Neither measures chat quality.

## Rebuild from NVIDIA BF16

Use a fresh Linux x86-64 directory, a little-endian CPU, Python 3.12 and a filesystem supporting sparse files and hard links. Read the [license and source notices](https://huggingface.co/paulccg/Nemotron-Dory2.0-4B-Last-Loop-GGUF/blob/main/NOTICE). From this repository’s root run the [Dory build commands](../README.md#reproduce-the-grid) through the `unset` line. Keep that shell open. The conversion only needs NVIDIA’s header from the grid.

```bash
set -eu
umask 077
python3 -m pip install numpy==2.5.5 PyYAML==6.0.5 requests==2.34.2 tqdm==4.70.2
export PYTHONPATH="$DORY_SRC/gguf-py" OPENBLAS_NUM_THREADS=1
t=tools/dory/last_loop
w="$work/last-loop"
mkdir "$w"
bash "$t/build.sh" "$w/dory-header"
bash "$t/rows.sh" "$w/rows.so"
headfile="$w/nvidia.header"
curl -fLsS --range 0-7917023 --max-filesize 7917024 \
  https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF/resolve/a08b6fd522cfca5b2a5d63cb075073da944125c9/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf \
  -o "$headfile"
echo "4db375e5bc9530aef7f6ec15f0942bbbf4a27b62abad8d0a141c9bbaf33f8f05  $headfile" | sha256sum --check -
python3 "$t/convert.py" --header "$w/dory-header" --library "$w/rows.so" \
  --stream --fetch-matrices --matrices "$w/matrices" --out "$w/full"
python3 "$t/check_rows.py" "$headfile" "$w/dory-header" "$w/rows.so" "$w/matrices"
python3 "$t/audit.py" "$w/full" "$headfile" "$DORY_BIN/libggml-base.so" "$w/full/audit.json"
```

Allow at least 4 GB of free space after building the tools. The stream reads the full 8,243,634,912-byte source once. With the pinned original on disk, replace `--stream` with `--bf16 /path/to/original.gguf` and use the original file as `headfile` instead of fetching its prefix. [convert.py](convert.py) checks the source hash before giving the new file its final name. Different builds and CPU features may affect quantization. Compare the output, [tensor journal](https://huggingface.co/paulccg/Nemotron-Dory2.0-4B-Last-Loop-GGUF/blob/main/tensors.jsonl) and [conversion summary](../../../data/dory-last-loop/conversion.json) before comparing scores.

A disk reserve stopped our conversion at a tensor boundary. We verified all 641 completed entries against the source stream and partial output, then wrote the final 133. For an interrupted run, stop any remaining writer and check the journal and partial file first. The optional `--resume-journal SHA256 --ggml "$DORY_BIN/libggml-base.so"` arguments require the digest of the saved journal and the original libraries. Recovery rejects a partial tensor or a changed prefix. A new output directory is simpler if you cannot verify the checkpoint.

## Run the checks

```bash
python3 "$t/plans.py" "$w/full" "$work/plan" "$DORY_BIN/llama-fit-params" "$w/full/plans.csv"
python3 "$t/chat.py" "$w/full" "$DORY_BIN/llama-server" "$w/chats"
```

[plans.py](plans.py) compares 192 settings to the sizing CLI and checks the file defaults once more without overrides. [chat.py](chat.py) starts a private local server twice with the complete model at 4K. The [four answers and buffer readings](../../../data/dory-last-loop/chat.json) cover only two short prompts, with F16 and Q8_0 caches. The [packaged CPU server](../../../data/dory-last-loop/kit-chat.json) reproduced all four responses and token counts with the same buffer sizes. We did not test long-context accuracy or GPU memory. For a test with more predictions, follow the [WikiText-2 procedure](perplexity.md).
