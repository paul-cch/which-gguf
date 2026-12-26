# How fast is your GGUF once the chat fills up?

[Open the llama-bench reader](https://paul-cch.github.io/which-gguf/llama-bench/) · [Save the offline page](https://github.com/paul-cch/which-gguf/releases/download/coding-fit-v1.2.0/llama-bench.html) · [Try a coding task](https://paul-cch.github.io/which-gguf/llama-bench/#task=ISTA-DASLab%2FMuse-Glimmer-1.5-30B-GSQ-RCO-GGUF%3AIQ2_XS)

Our sample generated 128 tokens at **47.82 tokens/s** with an empty cache. With 3,072 tokens already in the cache it ran at **13.48 tokens/s**. Try the same test with your usual layer split, cache and hardware. A short benchmark at the beginning of a chat can give an optimistic estimate for the end.

## Run it

Put [llama-bench](https://github.com/ggml-org/llama.cpp/tree/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/tools/llama-bench) on your path. Replace `model.gguf` with a local text model. Choose a new output file. This test needs room for at least 3,584 tokens. Use smaller depths if necessary.

```sh
llama-bench --offline -m model.gguf -p 512 -n 128 -d 0,1024,3072 -r 3 -o json > speed.json
```

1. Open `speed.json` in the reader. Choose `tg128` to see how quickly the model generates 128 tokens. Choose `pp512` to see how quickly it processes 512 input tokens.
2. Select a bar. Its depth is the number of tokens already in the cache at the start of the test. The reader shows the mean rate and the reported standard deviation across repetitions. Equal depths in separate rows stay separate.
3. Enter a reply length. The reader divides the token count by the selected rate. This assumes a constant speed and excludes prompt time. Long replies can slow down as the cache grows. A combined `pp+tg` result can only time that mix of work.
4. To compare two settings, run the command again with one change and a new filename. Open both reports together. Use **Test and settings** to switch between them.

The reader accepts JSON, JSONL, CSV and one intact llama-bench Markdown table per file. It accepts up to eight files, 4 MiB and 2,000 tests in total. JSON preserves the most detail. Use separate files for Markdown runs because the table can omit settings. An older JSON report without `n_depth` shows an unknown depth. The reader checks sample rates against the reported mean when timings are available.

## What gets shared

Opening a file, pasting text and calculating a reply time work offline. The page reads files into the current tab and does not upload them. A raw report can include your hardware, timestamp and local paths. Review it before sharing it elsewhere.

**Share chart** previews a Markdown table and link for the selected test, up to 20 readings. The link encodes only the prompt and generation lengths, depths, mean rates and reported standard deviations in the URL fragment. Anyone with the link can read or change the numbers. **Save numeric CSV** includes all readings with a series number. Both exports omit the model, hardware and filenames.

## Budget time for coding output

In **Coding tasks**, pick a build and choose **Load OpenEvals figures**. This optional step needs an internet connection even in the saved page. It reads four files from the [26 December 2026 OpenEvals snapshot](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard/tree/497784eade9e6d78981d7e984f1685b213d29513). It requests the same files for every selection, omits credentials and checks [their SHA-256 digests](../../docs/coding-models/ranking.js) before reading the figures.

For example, the first Pi attempt with ISTA’s Glimmer IQ2_XS averaged 48,686 output tokens per DeepSWE task, including unsuccessful tasks. At an illustrative 25 tokens/s, that much output takes **32 min 27 s**. To finish the output in 30 minutes at a constant rate, you need at least **27.05 tokens/s**, rounded up to two decimals. Reading prompts, running tools and waiting for the server take extra time.

- `index.json` identifies the first Pi attempt. The [join](../../docs/llama-bench/tasks.js) checks the model, publisher, quantization, task counts, first-attempt scores and run identities across the source files. It also checks the repository in the 28 token records that name one. Another 43 omit that field and three leave it null. These labels cannot establish the exact weights or launch flags.
- `results.json` has a matching Pi output count for all 74 builds. For QUASAR IQ2_S the first Pi attempt averaged 116,859 output tokens. Using the terminus-2 row would give 244,356. Reasoning and answer token means can differ from the total by one token through rounding.
- `tb21.json` and `speed.json` describe Terminal-Bench 2.1, a different workload. Its median covers responses of at least 256 output tokens and includes queueing and prompt processing. The calculator uses the speed you enter.

A rate from another model or device gives a hypothetical scenario. For a useful local estimate, measure the same build at a representative depth. The source trials cannot predict success or elapsed time on your tasks. [Check RAM and VRAM first](https://paul-cch.github.io/which-gguf/coding-models/split/).

## Reproduce the sample

We used [SmolLM2-135M-Instruct Q4_K_M](https://huggingface.co/unsloth/SmolLM2-135M-Instruct-GGUF/blob/9e6855bc4be717fca1ef21360a1db4b29d5c559a/SmolLM2-135M-Instruct-Q4_K_M.gguf) and llama.cpp b13638 on a shared Linux CPU. Other work can affect the measurements. The [sample JSON](../../docs/llama-bench/example.json) keeps the timings and test settings. It omits machine identifiers, timestamps and other process details.

```sh
model=SmolLM2-135M-Instruct-Q4_K_M.gguf
echo "ed5fa30c487b282ec156c29062f1222e5c20875a944ac98289dbd242e947f747  $model" | sha256sum -c -
llama-bench --offline -m "$model" -ngl 0 -t 1 -fa on -p 512 -n 128 -d 0,1024,3072 -r 3 -o json > sample.json
```

| Tokens already cached | Prompt processing, tokens/s | Generation, tokens/s |
| ---: | ---: | ---: |
| 0 | 84.72 ± 5.48 | 47.82 ± 1.11 |
| 1,024 | 63.00 ± 3.53 | 26.23 ± 1.71 |
| 3,072 | 40.96 ± 5.74 | 13.48 ± 0.60 |

## Rebuild the offline page

Run from the root of the [coding-fit-v1.2.0 checkout](https://github.com/paul-cch/which-gguf/tree/coding-fit-v1.2.0) with Node 22 or later and Python 3.10 or later. These steps require no weights or network access.

```sh
node --test tests/llama-bench.test.js
python3 -IB tools/llama_bench/bundle.py llama-bench.html
```

Use `--refresh` to rebuild `example.js` after changing the sample or the list of coding models. The bundle includes [Papa Parse 5.7.2](https://www.npmjs.com/package/papaparse/v/5.7.2) under its [MIT license](../../docs/llama-bench/PAPAPARSE-LICENSE.txt). The builder checks the parser and license digests and embeds the font and code licenses. [OpenEvals](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard) supplies the external benchmark results on request.
