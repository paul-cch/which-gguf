# Does the KV cache change which answer Qwen4 picks?

[Read the first results and batching follow-up](batching.md) · [Run this test on a local GGUF](kv-choices.md) with the Linux kit. It includes a 48-question setup check and the full validation run.

[Explore the 111 Q4 changes by question](https://paul-cch.github.io/which-gguf/kv-choices/) or [compare the two SmolLM2 files](choices-viewer.md).

[The matched-window experiment](matched.md) checks the probability of the next word. A model can assign a word slightly less probability and still choose the same answer. This follow-up asks how often a change of cache format reverses a choice between two answers.

We chose the question and files after seeing the [short-context perplexity study](large.md). We set the scoring and comparison rules below before scoring the Qwen4 answers. This is an exploratory test on one compact weight conversion.

[Check all three accuracy scores and six question groups](https://paul-cch.github.io/which-gguf/kv-precision/#answers=pair). The [separate four-passage test](matched.md) compares next-token predictions at two context lengths.

## What counts as an answer?

Use all 1,267 items from the [WinoGrande validation split](https://huggingface.co/datasets/allenai/winogrande/tree/01e74176c63542e6b0bcb004dcdea22d94fb67b5/winogrande_xl). Each item has a sentence with a blank and two possible ways to fill it. We followed the [task definition](https://github.com/EleutherAI/lm-evaluation-harness/blob/65a25f43a712bceced763bcb2a1e31e16936253f/lm_eval/tasks/winogrande/default.yaml) and [input construction](https://github.com/EleutherAI/lm-evaluation-harness/blob/65a25f43a712bceced763bcb2a1e31e16936253f/lm_eval/tasks/winogrande/preprocess_winogrande.py) from EleutherAI’s evaluation harness. The scorer here uses the llama.cpp C API.

1. For each option, take the words before the blank and append the option. This is the prefix. The target is a space followed by the trimmed text after the blank. Use no chat template, examples or reasoning prompt.
2. Tokenize the prefix and the entire sentence separately with the GGUF vocabulary. Check that the entire prefix survives unchanged and that both options give exactly the same target IDs. Include the model’s normal start token if it has one.
3. Score every target, including the first token following the option and the last token of the sentence. Sum the log probabilities of the targets under each prefix. Choose the option with the higher total. Record exact ties and give them to option one. Only the evaluator sees the answer key.
4. Each cache setting scores 2,534 sentences, with 53,111 decoded tokens and 14,200 target tokens. The longest sentence in this build is **37 tokens**. This measures a short reading task. It cannot tell us whether the model can find a fact in a long document.

The reference [CSV prepared for llama.cpp](https://huggingface.co/datasets/ikawrakow/winogrande-eval-for-llama.cpp/blob/93f7fb0697ca6cd2c7e5727dcba3b7200fa4014c/winogrande-debiased-eval.csv) has the same sentences, options and labels in the same order as the AllenAI validation Parquet. We compared every field. The XL and debiased validation files have the same SHA-256, `f9d914d1818c0aba98cabdf8af2bc4bd943c462b9c5e7062647e05c2ce3315d1`.

## Why a separate scorer?

The [b13638 WinoGrande code](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/tools/perplexity/perplexity.cpp#L1216-L1233) marks an indexing issue with a `FIXME`. When the remaining text is short, the first score for option two can come from the wrong row. With this Qwen4 tokenizer, 46 items enter that branch. That count tells us how often the branch runs. It cannot tell us how many answers would change.

[Our scorer](wino_score.cpp) keeps the two prefixes in independent sequences. It groups sentences by length, clears the context between batches and asks llama.cpp for the rows that predict the shared target. With eight sequences, one sequence and the order of the items and options reversed, the selected answers agreed on the first 16 items for each of two smaller controls. We checked SmolLM2 135M with F16 and Qwen3.5 0.8B with Q4_0 against a separate implementation that decoded each whole sentence, returned every row and summed log probabilities with NumPy. The largest absolute difference in total negative log likelihood across these checks was under 0.0048. We also check the first 24 Qwen4 items one at a time with F16 to expose sensitivity to batching.

## What stays fixed?

Use [compact Qwen4 35B A3B UD-IQ2_XXS](https://huggingface.co/paulccg/Qwen4-35B-A3B-Engram-GGUF/tree/a20944f55e6a5371e9e8ba8584f52cdace9a4ae0) and the official b13638 Linux CPU libraries, with the Haswell backend and four threads. Use Flash Attention, the standard attention rotation, no weight repacking, at most eight separate sequences of 256 positions each and batches of at most 128 tokens. Check both file hashes against [the manifest](large_inputs.json).

Test F16, Q8_0 and Q4_0, with the same format for keys and values. Split the rows into six groups by zero-based row number modulo six. Try the six possible orders of the formats once each, so that each format appears twice in each position. The extra serial check stays separate. There are 18 main runs and one control.

The primary comparison counts Q4_0 gains and losses against F16 on the same items. Also compare Q8_0 with F16 and Q4_0 with Q8_0. Report accuracy, changed decisions, gains, losses and ties for every comparison, both overall and by group. These are descriptive counts over the validation split. Small net differences can hide changes in both directions. The items can be related, and we cannot rule out overlap with training data.

Q4_0 uses blocks of integers. It differs from NVFP4. The b13638 command line [accepts these KV types](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/common/arg.cpp#L279-L296) and [rejects FP8 caches on Qwen4](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/src/llama-context.cpp#L4991-L5007). With the two real headers, `llama-fit-params` rejected `f8_e4m3` on either side or both sides of the cache and rejected `nvfp4` at argument parsing. F16, Q8_0 and Q4_0 all returned plans.

## Run it locally

Use Linux with Python 3.11 or later. Set `LLAMA_SRC` and `LLAMA_BIN` as in [the matched study](matched.md#run-on-your-own-text), and `QWEN_FIRST` to the first of the two compact GGUFs. Keep both shards together. The only download in these commands is the 155,325-byte CSV.

```sh
hf download ikawrakow/winogrande-eval-for-llama.cpp winogrande-debiased-eval.csv \
  --repo-type dataset --revision 93f7fb0697ca6cd2c7e5727dcba3b7200fa4014c \
  --local-dir ./wino-input

bash tools/cache_study/build-wino.sh "$LLAMA_SRC" "$LLAMA_BIN" ./wino-score
python3 tools/cache_study/wino.py --model "$QWEN_FIRST" --runtime "$LLAMA_BIN" \
  --binary ./wino-score --csv wino-input/winogrande-debiased-eval.csv --out ./wino-private
python3 tools/cache_study/wino.py --check \
  --csv wino-input/winogrande-debiased-eval.csv --out ./wino-private
```

The second Python command reads the saved checkpoints and recomputes the comparisons without loading the model. Keep the input text, scores and logs private. The summary in `report.json` uses zero-based item IDs. Check for failures or omitted settings before interpreting it. If the run stopped cleanly between settings, add `--resume` to the first Python command. Inspect an interrupted log before doing any more work.

WinoGrande is by Sakaguchi, Le Bras, Bhagavatula and Choi. See [the original paper](https://arxiv.org/abs/1907.10641) for the dataset design and limitations.
