# Does your GGUF change its answers with a smaller KV cache?

Run one local model with F16, Q8_0 and Q4_0. **KV Choices counts the questions that change**, including correct answers lost and new ones gained. It uses [WinoGrande](https://huggingface.co/datasets/allenai/winogrande), a short English reading task. It runs on CPU and leaves your model alone.

**[Try one sentence in the browser](https://paul-cch.github.io/which-gguf/kv-lab/)** with a small SmolLM2 GGUF. See which tokens moved the score and compare with a native CPU run. The 64 examples in the browser have no answer key. The kit below uses the labeled WinoGrande split.

**[Test Q8 keys against Q8 values](choices-mixed.md)** with `--mixed`. [Explore all 14 builds](https://paul-cch.github.io/which-gguf/kv-choices/#model=mixed-qwen4&cache=pair) before running your own.

## Try 48 questions

Use x86-64 Linux, Python 3.10 or later, a Haswell-compatible CPU (AVX2, FMA, F16C and BMI2), glibc 2.34 or later, libstdc++ with GLIBCXX_3.4.30 and GNU OpenMP. The [Linux download](https://github.com/paul-cch/which-gguf/releases/tag/kv-choices-v1.1.0) includes two scorers and four CPU libraries. You need no Python packages, compiler, GPU or account.

Check the two files from the same release in a fresh directory, then unpack the kit.

```sh
sha256sum -c SHA256SUMS
tar -xzf kv-choices-linux-x86_64.tar.gz
(cd kv-choices && sha256sum -c SHA256SUMS)
```

Choose a **trusted local GGUF**. For a split model, select the first numbered part and keep the others beside it. Use a standard download with all its parts. This kit cannot attach a separate lookup table, draft model or image projector. It uses text only.

```sh
model='/path/to/model.gguf'
./kv-choices/kv-choices "$model" --download
```

`--download` fetches just the [155,325-byte CSV](https://huggingface.co/datasets/ikawrakow/winogrande-eval-for-llama.cpp/blob/93f7fb0697ca6cd2c7e5727dcba3b7200fa4014c/winogrande-debiased-eval.csv) and checks its SHA-256. It never fetches weights. Run with `--inspect` first to test the tokenizer without scoring. The quick run checks the first 48 questions. Use it to test the setup before committing time to a full run.

## Put Q8 on just one side of the cache

Add `--mixed` to test F16, Q8 keys with Q4 values, and Q4 keys with Q8 values. Use the same switch with `--full` to check the entire split. The command prints the KV memory that llama.cpp reported, rounded to two decimal places. [How to compare the two mixed settings](https://github.com/paul-cch/which-gguf/blob/kv-choices-v1.1.0/tools/cache_study/choices-mixed.md)

```sh
./kv-choices/kv-choices "$model" --download --mixed --out quick-mixed.json
```

## Run all 1,267 questions offline

Download the CSV once in a new directory. You can transfer it and the kit to an offline machine.

```sh
curl -fL 'https://huggingface.co/datasets/ikawrakow/winogrande-eval-for-llama.cpp/resolve/93f7fb0697ca6cd2c7e5727dcba3b7200fa4014c/winogrande-debiased-eval.csv' -o wino.csv
echo '6726173ef65ffdc4abb0d28b755375d288ffb3eb41633bd833288c411c8ebf7c  wino.csv' | sha256sum -c -
./kv-choices/kv-choices "$model" --csv wino.csv --inspect --full
./kv-choices/kv-choices "$model" --csv wino.csv --full --threads 4 --out my-results.json
```

The full run hashes every model part, then makes 19 scoring passes. It can take hours on a large model. Use a machine with room for the model and the runtime. The kit tests each format in a separate process with up to eight 256-token sequences. It stops if the tokenizer changes the target between the choices, the cache setting fails, the model changes or any answer is missing. Incomplete runs produce no comparison. Use the [Qwen4 research runner](https://github.com/paul-cch/which-gguf/blob/main/tools/cache_study/wino.md) if you need to resume that specific experiment.

## Read the result

For the standard three caches, [open the viewer](https://paul-cch.github.io/which-gguf/kv-choices/) and select the JSON you saved with `--out`. Compare two runs, inspect changed questions, and export a row-by-row CSV. [Download the offline version and see the measured examples](https://github.com/paul-cch/which-gguf/blob/kv-choices-v1.1.0/tools/cache_study/choices-viewer.md). Read mixed results in the terminal or the saved JSON. The original viewer accepts only the standard formats.

1. **Correct** counts correct choices for the first cache in the row. The second column names the reference. For a mixed pair, the first type applies to keys and the second to values.
2. **Changed** is the number of questions where the two settings chose different words. Each change either gained a correct answer or lost one. Equal overall scores can hide changes in both directions.
3. **Ties** counts equal scores for the two words. The first word wins exact ties. The full run repeats the first 24 questions with F16 one sentence at a time. If that changes choices, batching itself matters.
4. **Privacy**. The report contains checksums, settings, counts and zero-based question numbers. A file hash can identify a model. The report omits local paths, input text and raw scores. Nothing is uploaded. The scorer uses a private temporary directory and removes it on normal exit.

## What this measures

For each question, the scorer fills the blank both ways and compares how likely the rest of the sentence is under each prefix. It checks that both endings have exactly the same token IDs, then sums their log probabilities. It uses the model's normal start token, no chat template and no generated explanation. It never receives the answer key.

The full run assigns rows to six groups by their zero-based index modulo six. Each group tries the three cache formats in a different order. Every format appears twice in each position. The scorer runs [llama.cpp b13638](https://github.com/ggml-org/llama.cpp/releases/tag/b13638) with Flash Attention, the standard cache rotation, no weight repacking, 128-token batches and 128-token microbatches. This uses the same [independent scorer](https://github.com/paul-cch/which-gguf/blob/main/tools/cache_study/wino_score.cpp) and [comparison rules](https://github.com/paul-cch/which-gguf/blob/main/tools/cache_study/wino.md) as the Qwen4 study.

Use the same model, build, machine and thread count for a comparison. The quick and full runs group sentences differently, so even a shared question can change. Q4_0 is a block-integer format. Results do not transfer directly to NVFP4, longer contexts, chat, coding or GPU kernels. A model may have seen these questions in training.

## Build from source

The [repository](https://github.com/paul-cch/which-gguf/tree/kv-choices-v1.1.0/tools/cache_study) includes the runner and C++ source. Set `LLAMA_SRC` to a clean llama.cpp checkout at `cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4` and `LLAMA_BIN` to the extracted [b13638 Ubuntu x64 CPU directory](https://github.com/ggml-org/llama.cpp/releases/download/b13638/llama-b13638-bin-ubuntu-x64.tar.gz). The archive's SHA-256 is `62c807f09f4450e346cbd288115e13950ff49f4ff8ad6bf86650ed4eb7aa09e4`. From the Which GGUF? repository root, run the following.

```sh
bash tools/cache_study/build-wino.sh "$LLAMA_SRC" "$LLAMA_BIN" ./wino-score
bash tools/cache_study/build-wino-mixed.sh "$LLAMA_SRC" "$LLAMA_BIN" ./wino-score-mixed
python3 -IB tools/cache_study/kv_choices.py "$model" --csv wino.csv \
  --binary ./wino-score --runtime "$LLAMA_BIN" --threads 4 --full
```

Use `--mixed --binary ./wino-score-mixed` for the two mixed pairs. Building the second scorer requires GNU patch. It applies the cache change in a temporary directory, preserving the original C++ source.

Only pass a scorer you trust to `--binary`. The kit checks the bundled executable and library hashes. A local compiler can produce a different binary. The report records its SHA-256. To reproduce the release archive with the original scorer binaries, run `python3 tools/cache_study/choices_bundle.py ./wino-score "$LLAMA_BIN" "$LLAMA_SRC" ./new-output --mixed ./wino-score-mixed`. The release includes the MIT notices for Which GGUF? and llama.cpp. It contains no questions or model weights.

WinoGrande is by Sakaguchi, Le Bras, Bhagavatula and Choi. See [the paper](https://arxiv.org/abs/1907.10641) and the [validation split](https://huggingface.co/datasets/allenai/winogrande/viewer/winogrande_xl/validation). We checked that the sentences, options and answers in the CSV prepared by ikawrakow match the validation rows in order.
