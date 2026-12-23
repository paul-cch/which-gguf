# Does a smaller Qwen4 vision file change the answer?

This is a paired spot check on [ChartQA](https://aclanthology.org/2022.findings-acl.177/) by Masry, Long, Tan, Joty and Hoque. For each of 100 chart questions, keep the prompt, image, Qwen4 text model and decoding settings constant. Change just the vision file. Compare both Q8 versions with Unsloth’s BF16 reference.

## Protocol

1. Read the [pinned ChartQA test file](https://huggingface.co/datasets/HuggingFaceM4/ChartQA/tree/b605b6e08b57faf4359aeb2fe6a3ca595f99b6c5) in stored row order. Within each of the two groups (human and machine), sort by SHA-256 of the UTF-8 string `which-gguf-chartqa-v1/{i}` where `i` is the zero-based decimal row index. Take the first 50 from each sorted group and alternate between them. Include every selected question. Several questions can refer to the same chart.
2. Run [llama-server b13638](https://github.com/ggml-org/llama.cpp/releases/tag/b13638) locally on a private Unix socket, one model at a time. Use CPU, four threads, no weight repacking, the default automatic loading of large tables, Flash Attention, 4,096 context tokens, batches of 512, microbatches of 128 and an F16 KV cache. Cap image tokens at 1,024. Use no prompt cache. Pass each chart as its original PNG, followed by its question and the instruction below. Use greedy decoding with reasoning off, seed 44 and a limit of 64 new tokens.
3. For each Q8 variant, count how often its answer differs from BF16. Ignore leading and trailing whitespace and capitalization. Check whether each change gains or loses a correct answer. Also report agreement with the reference and scores by question group.
4. Score exact matches and [relaxed accuracy](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/main/lmms_eval/tasks/chartqa/utils.py). For a nonzero numerical target, allow an absolute difference up to 5% of its magnitude. Parse numbers ending in `%` as fractions. For zero and other labels, require the exact normalized string. Leave units and punctuation in place. A length-limited response still counts.

> Answer with the shortest possible word, phrase or number. Do not explain.

This sample is 4% of one public test split. It can reveal differences in generated answers. It cannot establish equivalence, full-test accuracy, general OCR ability, training-set independence or behavior under other inference settings. The reference itself uses quantized text weights.

## Reproduce

Use Python 3.12 on Linux with the official Linux x86-64 llama.cpp b13638 release, a compatible CPU, room for roughly 31 GiB of files and enough RAM for the model. The [vision build guide](README.md#exact-build-used-for-the-published-file) gives the binary URL and SHA-256. Set `LLAMA_LIB_DIR` to the extracted folder and put it on `LD_LIBRARY_PATH`. Allow time for 300 local inferences. The script checks digests before loading. Use a private working directory.

```sh
umask 077
python3 -m pip install pyarrow==27.0.0 numpy==2.5.5
mkdir -p inputs
base=https://huggingface.co
src="$base/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad"
for i in 1 2; do
    f=Qwen4-35B-A3B-UD-Q3_K_XL-0000$i-of-00002.gguf
    curl -fL "$src/UD-Q3_K_XL/$f" -o "inputs/$f"
done
curl -fL "$src/mmproj-BF16.gguf" -o inputs/bf16.gguf
curl -fL "$base/ggml-org/Qwen4-35B-A3B-GGUF/resolve/3491e7cd686ae33d406931faf76db98fc6cb9c06/mmproj-Qwen4-35B-A3B-Q8_0.gguf" -o inputs/standard.gguf
curl -fL "$base/paulccg/Qwen4-35B-A3B-mmproj-GGUF/resolve/1ee3fe9773cc303b0b553230278ebbd1e851f457/mmproj-Qwen4-35B-A3B-Q8_0.gguf" -o inputs/padded.gguf
curl -fL "$base/datasets/HuggingFaceM4/ChartQA/resolve/b605b6e08b57faf4359aeb2fe6a3ca595f99b6c5/data/test-00000-of-00001-e2cd0b7a0f9eb20d.parquet" -o inputs/chartqa.parquet
python3 tools/vision/chartqa.py --files inputs --server "$LLAMA_LIB_DIR/llama-server" --private .work/chartqa
```

The runner writes answer checkpoints and server logs to the private folder. Rerun the same command after an interruption. Only `chartqa.csv` is intended for sharing. It has row numbers, image digests, token counts, match flags and length-limit flags. The images, questions, reference answers and generated text stay out of the results. Respect the [dataset terms](https://huggingface.co/datasets/HuggingFaceM4/ChartQA) and the [model license](https://huggingface.co/Qwen/Qwen4-35B-A3B).

## Inspect the results

[Explore the comparison](https://paul-cch.github.io/which-gguf/qwen4-vision/#answers) or use the [300 paired scores](../../data/qwen4-chartqa.csv). The 100 questions cover 99 unique charts. No generation reached the length limit.

| Projector | Exact | Relaxed | Changed from BF16 | Gained, relaxed | Lost, relaxed |
|---|---:|---:|---:|---:|---:|
| Unsloth BF16 | 81 | 87 | 0 | 0 | 0 |
| ggml-org Q8 | 80 | 85 | 6 | 0 | 2 |
| Padded Q8 | 82 | 87 | 6 | 1 | 1 |

Run from the repository root to reproduce the counts by question source, build the interactive question data and export the two typed tables for the [Hugging Face dataset](https://huggingface.co/datasets/paulccg/which-gguf).

```sh
python3 tools/vision/results.py --chartqa data/qwen4-chartqa.csv --view docs/qwen4-vision/questions.json
python3 tools/vision/tables.py
```

The [original protocol](https://github.com/paul-cch/which-gguf/blob/fd85ed7/tools/vision/chartqa.md) compared each Q8 projector to BF16. As a follow-up, we also checked the Q8 answers directly against each other. They differed on [six questions](../../data/qwen4-chartqa-q8.json), all human-written. This comparison needs the private checkpoints because the public CSV only records matches to BF16. It reports row numbers and the CSV checksum.

```sh
python3 tools/vision/compare_q8.py .work/chartqa
```
