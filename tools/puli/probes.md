# Eight short prompts on a CPU

Powered by Loyal Puli 30B by [Loyal](https://loyal.ai) for the original files. The two other formats are based on Loyal Puli 30B by [Loyal](https://loyal.ai). Which GGUF? rearranged ternary groups for the memory-mapped AVX2 runner and requantized restored projections for the mixed Q4_K_M GGUF.

This is a functional check of three file layouts. Eight easy prompts cannot measure overall model quality. A separate development check asked for the result of 2 + 2. That question does not enter these results.

## Protocol

[probe.py](probe.py) fixes the questions and expected answers in source. The cases cover addition, copying a code, a capital city, spelling a number in Spanish, counting, extracting a field, interpreting a hex color and sorting. All eight count, including empty or truncated answers.

1. Use the original chat template with low reasoning strength. Append the assistant’s user-facing channel marker to put every run directly in answer mode. Sample greedily, with four CPU threads and a maximum of 16 new tokens. There are no tools, retries or loop corrections.
2. Use the original packed files with the AVX2 runner, then the memory-mapped files with the same runner. Repeat the mapped run with two-pass activation quantization. The runner caches only the fixed template prefix. Each question starts a fresh sequence.
3. For the GGUF, use llama.cpp b13638 on the CPU with repacking off, a 2,048-token context and Flash Attention. Before generating each answer, check that llama-tokenize gives the same complete prompt IDs, including the beginning-of-sequence token. Run llama-completion from scratch on each question. Its startup and prefill costs differ from those of the resident Python runner.
4. Strip surrounding whitespace, case-fold, drop a single terminal period and ignore spaces around commas. Require an exact match after that. No judge model or manual corrections.
5. [compare.py](compare.py) verifies prompt digests in all runs and exact output-token equality between the two one-pass AVX2 formats. It exports match flags without generated text. Only compare timings with the same startup and caching procedure. Peak RSS includes resident file-backed pages. The b13638 reading is the largest child process.

## Reading the completion output

The first GGUF run counted llama-completion’s terminal status line as part of the answer and reported zero matches. [b13638 prints a trailing ` [end of text]` when generation ends](https://github.com/ggml-org/llama.cpp/blob/b13638/tools/completion/completion.cpp#L927-L930). The corrected probe drops that one terminal marker before comparing the text and records whether the marker appeared. The first run saved flags without the answer strings, so the correction requires running **all eight** GGUF cases again. No question, template, expected answer, sampling parameter or scoring rule changed. The native runner already excluded control tokens.

## CPU results

The [three tests](../../data/puli-cpu.csv) each matched seven of the eight target answers and missed the copying instruction. They produced identical token IDs, including end markers. All 24 cases reached a stop token, and each response contained visible text. The [measurements](../../data/puli-cpu.json) include timing, peak RSS in KiB and hashes of the output token sequences. For the timing arrays, use the order of the eight cases within each engine in the CSV.

The two one-pass runs reached the first token in a median of 6.01 seconds with original files and 5.97 seconds with mapped files. Both measurements exclude file verification, model setup and processing the 42 shared prefix tokens. The small gap does not demonstrate a speed advantage. The point of mapping is to avoid converting the weights at every startup.

## GGUF results

The [corrected run](../../data/puli-gguf.json) reached the end marker on all eight cases. It matched the same seven targets as the native versions, and missed the copying task. For every prompt, the complete tokenized input and the number of decode steps matched the first GGUF run. We retained no answer text from that run, so we cannot compare its exact outputs. Peak RSS across the eight llama-completion processes was 18.16 GiB. The [combined CSV](../../data/puli-comparisons.csv) includes all four configurations, with the two-pass run labeled `precise`.

In a separate single-turn chat, llama-cli generated the expected answer using the embedded chat template at low reasoning strength. That test used 2K context and F16 cache. [21 buffer plans](../../data/puli-memory.csv) agreed with llama-fit-params at whole-MiB precision for these CPU settings with repacking off. The repacked subset column describes the default planner layout. Never add it to the total. The quickstart disables repacking.

Rebuild the [guide measurements](../../docs/loyal-puli-30b/results.json) with `python3 tools/puli/guide.py` from the repository root.

## Reproduce

Install the [CPU runner](../../puli-cpu/), review the model terms, and set `original` and `mapped` to the respective checkpoint directories. The two CPU layouts have different checksum manifests. Set `model` to the finished GGUF and `LLAMA_LIB_DIR` to the [b13638 Linux folder](../vision/README.md#exact-build-used-for-the-published-file).

```sh
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
out="$(mktemp -d)"
python3 tools/puli/probe.py --files "$original" --engine original --out "$out/original.json"
python3 tools/puli/probe.py --files "$mapped" --engine mapped --out "$out/mapped.json"
python3 tools/puli/probe.py --files "$mapped" --engine precise --out "$out/precise.json"
python3 tools/puli/probe.py --files "$original" --engine gguf --gguf "$model" \
  --bin "$LLAMA_LIB_DIR" --out "$out/gguf.json"
python3 tools/puli/compare.py "$out"/*.json --out "$out/checks.csv"
```

For a tokenizer check alone, change `--engine gguf` to `--engine tokens` and write the result outside the comparison folder.
