# Can Loyal Puli 1.5 use 500K or 1M tokens?

**Yes, on one three-code lookup at each length.** Puli returned the exact answer from a million-token input in 19 min 7 s on one A100. We used the original packed weights and Loyal’s CUDA runner. For everyday use, start with the advertised 131,072 positions.

[Try fresh codes in your browser](https://paul-cch.github.io/which-gguf/recall/) · [Get the offline kit](https://github.com/paul-cch/which-gguf/releases/tag/three-codes-v1.0.0)

[Try different lengths](https://paul-cch.github.io/which-gguf/loyal-puli-1-5/#cuda) · [Get six prompts and a scorer](#try-a-prompt) · [Read the ten checks](trace-results.json)

Powered by Loyal Puli 1.5 by [Loyal](https://loyal.ai). These are independent tests. Read the [license](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/blob/0a1513241ed08e53fcc3e6695f7bb0b69249c4a4/LICENSE-NAL.txt) and [usage policy](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/blob/0a1513241ed08e53fcc3e6695f7bb0b69249c4a4/USAGE_POLICY.md) before using the model. The model is for adults. Keep the credit visible.

## Four retrieval tests on an A100

We gave Loyal’s packed Puli 1.5 checkpoint a list of parcels. Three records have names. The others have six-digit IDs. The model had to return the codes for Cedar, Orchid and Sparrow in that order, with no other text. We used one prompt per length and started a fresh process for each prompt.

| Input tokens | Rows | Exact answer | Tokens generated | Elapsed | Peak PyTorch allocation |
| ---: | ---: | :---: | ---: | ---: | ---: |
| 2,048 | 185 | Yes | 85 | 32.78 s | 7.952 GB |
| 130,560 | 13,036 | Yes | 84 | 113.53 s | 9.661 GB |
| 500,000 | 49,980 | Yes | 109 | 455.94 s | 14.582 GB |
| 1,000,000 | 99,980 | Yes | 99 | 1,146.70 s | 21.242 GB |

The 1M prompt put the three records at token offsets **50,156**, **500,064** and **949,963**, counting from zero with the low-effort chat template. The same three target codes appear in each prompt. Each occurs once per list. All four replies stopped on their own before the 512-token cap.

**What this establishes.** Puli retrieved three conspicuous labels in a synthetic list on these four attempts. A single correct answer at 1M provides little evidence about repeated trials, similar-looking names, summaries or reasoning across documents. Stay within Loyal’s advertised 131,072 positions for ordinary use. The official Mac runner and GGUF files have their own limits.

**How we measured.** We ran the [original packed checkpoint](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/tree/0a1513241ed08e53fcc3e6695f7bb0b69249c4a4) on 25 December 2026 on one NVIDIA A100-SXM4-80GB. We used Python 3.12.3, PyTorch 2.14.0+cu126, CUDA 12.6, Triton 3.8.0 and Transformers 5.25.1. [Loyal’s chat.py](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/blob/0a1513241ed08e53fcc3e6695f7bb0b69249c4a4/chat.py#L59-L73) ran with `--strength low --prefill 2048 --max-tokens 512`. The timer includes launching that process, verifying the checkpoint, loading the model, reading the input and generating the reply. It excludes the download. PyTorch reports its peak allocated bytes divided by one billion. Leave extra memory for the driver and other processes.

**How to check it.** The [fixed prompts and scorer](https://github.com/paul-cch/which-gguf/releases/tag/puli-cuda-v0.3.0) were public before the test. The scorer looked only at the final text. It saved the scores and discarded the text, so the record cannot be graded again independently. To verify the prompt hashes, answer keys and consistency of the [recorded results](retrieval.json) without running the model, use Python 3.11+ in this directory.

```sh
python3 -I retrieval.py --out rebuilt
```

[Results CSV](retrieval.csv) · [Test with fresh codes](https://paul-cch.github.io/which-gguf/recall/#try) · [Count tokens with llama-server](local.md) · [Run the same checkpoint on CUDA](#run-the-packed-cuda-check)

## Which limit applies?

| Route | What we checked |
| --- | --- |
| [Mac with `puli_mlx.py`](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/blob/0a1513241ed08e53fcc3e6695f7bb0b69249c4a4/puli_mlx.py#L195-L196) | The runner caps input and reply together at **131,072**. A 131,071-token prompt leaves room for one token. A 131,072-token prompt is rejected. |
| [Loyal’s five GGUFs](../../../data/puli-1.5-loyal.json) | Q4_K_M, Q5_K_M, Q6_K, Q8_0 and TQ1_G all declare **131,072** in `muse-glimmer.context_length`. This is metadata. |
| [vLLM example](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/blob/0a1513241ed08e53fcc3e6695f7bb0b69249c4a4/README.md#L163) | Loyal sets the server limit to **131,072**. |
| [Packed CUDA with `chat.py`](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/blob/0a1513241ed08e53fcc3e6695f7bb0b69249c4a4/chat.py#L61-L66) | The code subtracts the input length from **1,048,576**, the [configured maximum](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/blob/0a1513241ed08e53fcc3e6695f7bb0b69249c4a4/config.json#L130). With a 512-token answer budget the largest prompt is 1,048,064. |

The advertised limit is **131,072**. Stay within it for everyday use. Beyond it, even a correct answer to one lookup task would give little evidence about summarization or reasoning.

## What changes with prefill size?

The [streaming code](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/blob/0a1513241ed08e53fcc3e6695f7bb0b69249c4a4/streaming.py#L18-L37) commits blocks of 2,048 tokens. With the default `--prefill 1024`, the first call processes 1,024 tokens. The next processes the same 1,024 together with the next 1,024. The first 2,048 input tokens cost 3,072 positions of work. Use **`--prefill 2048`** to avoid the replay.

| Tokens including chat template | Full KV with 512 reply tokens | Positions at 128 | At 1,024 | At 2,048 |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 32.5 MiB | 17,408 | 3,072 | 2,048 |
| 130,560 | 1.625 GiB | 1,106,688 | 196,096 | 130,560 |
| 500,000 | 6.21 GiB | 4,248,224 | 749,856 | 500,000 |
| 1,000,000 | 12.40 GiB | 8,496,960 | 1,499,712 | 1,000,000 |
| 1,048,064 | 13 GiB | 8,905,472 | 1,572,352 | 1,048,064 |

Full KV covers the BF16 keys and values of the 13 full-attention layers at **13,312 bytes per position**. The other 39 layers use sliding windows. Weights, saved states, work buffers and the runtime add to peak GPU use. Without a reply cap, the [full-attention reservation](README.md) is 13 GiB even for a short prompt. A smaller prefill does not change this reservation and can still produce a 2,048-token step. The position counts do not measure speed.

## Try a prompt

The [17 KB kit](https://github.com/paul-cch/which-gguf/releases/download/puli-cuda-v0.3.0/puli-context.pyz) creates and grades a fixed prompt locally with Python 3.11 or later. Each synthetic register contains three named parcels with unique six-digit codes, near the beginning, middle and end. Use a fresh conversation for each length and keep the answer key out of the input.

Run in a new directory. Saving and scoring work offline after the first download and need no weights.

```sh
curl -fLsS https://github.com/paul-cch/which-gguf/releases/download/puli-cuda-v0.3.0/puli-context.pyz -o puli-context.pyz &&
printf '%s\n' 'f017f5e189b5efc26c999fb92c4eb61d80de796e5a7ca7eea10d7e207100b64a  puli-context.pyz' | sha256sum -c - &&
python3 -I puli-context.pyz 500000 --save puli-500000.txt
```

Choose `512`, `2048`, `130560`, `500000`, `1000000` or `1048064`. At 1M the register has 99,980 rows. The target lines start at token offsets 50,156, 500,064 and 949,963. The counts include Loyal’s low-effort template. A different tokenizer, template, date or application wrapper can change the input length. Check the actual count and make sure the application has not shortened the prompt.

[Try the 512-token case on CPU](../#short-retrieval-test). With a 96-token reply limit the default command found all three codes in nine tokens. The same question with `--think low` used all 96 and found none. The default adds three tokens to start the answer. The [longer CUDA runs](#four-retrieval-tests-on-an-a100) used low effort and a 512-token answer cap.

Put just the final answer in `answer.txt` and match the length you used.

```sh
python3 -I puli-context.pyz 500000 --score answer.txt
```

- `exact` requires only the three codes in order, ignoring differences in whitespace.
- `codes_in_order` accepts extra words but requires exactly those three six-digit numbers in order.
- `found` scores each code separately. A list of guesses can contain a correct code, so check the other fields too.

The six fixed cases share one set of target codes to isolate length. To vary the codes, generate a fresh case with `--seed` as shown below. [Fixed keys and prompt hashes](prompts.json) · [Source](probe.py)

## Run the packed CUDA check

Use Python 3.11+ on Linux with a compatible NVIDIA GPU. Review [Loyal’s runner](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/tree/0a1513241ed08e53fcc3e6695f7bb0b69249c4a4) and [check CUDA before downloading](../cuda/README.md#before-downloading-weights). Loyal used PyTorch 2.14, Transformers 5.25.1 and Triton 3.8 on an H200. This test needs a full local copy in `Puli1.5`. The CPU runner’s smaller download omits Python files. No credentials are needed.

```sh
python3 -I puli-context.pyz 2048 --cuda Puli1.5
```

Start short. Watch the peak allocation and the output length. Try each longer input separately only if you have the memory and time. A run can fail, take a long time or exhaust memory.

```sh
python3 -I puli-context.pyz 130560 --cuda Puli1.5
python3 -I puli-context.pyz 500000 --cuda Puli1.5
python3 -I puli-context.pyz 1000000 --cuda Puli1.5
```

The kit checks the pinned manifest, license and small files, copies the verified runner to a temporary folder and links the 55 weights. Loyal’s loader verifies every listed file before loading weights. The original directory stays unchanged. The kit invokes `chat.py` with `--strength low --prefill 2048 --max-tokens 512`. It refuses to score an unexpected input length. It prints a JSON summary including the score, whether a final answer appeared, reply length, stop reason, elapsed seconds and peak PyTorch allocation in decimal GB. The timer includes startup, checksum checks and model loading. It omits generated text. No results are uploaded.

We verified the inputs and entry point for both supported releases and tested offline generation and grading on Python 3.11–3.14. The A100 results above use the 25 December checkpoint. The `--cuda` option executes Loyal’s Python code. A temporary run folder is not a security sandbox.

## Reproduce the CPU trace

Use Linux with a clean Python 3.12 environment. From this directory, download the tokenizer, configuration, license and code only.

```sh
python3 -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0
python3 -m pip install transformers==5.27.1 huggingface_hub==2.8.0
hf download LoyalAI/Loyal-Puli-1.5-30B LICENSE-NAL.txt SHA256SUMS config.json \
  tokenizer.json tokenizer_config.json chat_template.jinja chat.py puli_mlx.py \
  fa.py streaming.py --revision 0a1513241ed08e53fcc3e6695f7bb0b69249c4a4 --local-dir source-15
HF_HUB_OFFLINE=1 python3 -IB trace_context.py source-15 --tokens 1000000 --trace --out trace.json
python3 -IB -c 'import json; r=json.load(open("trace.json")); assert r in json.load(open("trace-results.json")); print("Trace matches")'
```

[The check](trace_context.py) uses the pinned tokenizer and template, fixing the date at 25 December 2026. It evaluates selected assignments from the two runners. It passes the real token IDs to `Stream.advance` with a counter in place of `_step`. The counter checks the slice of IDs and records how many positions reached each call. Separately, `--trace` passes the inputs as [PyTorch meta tensors](https://docs.pytorch.org/docs/2.16/meta.html) through the upstream stream code and an empty Glimmer model. It checks every layer’s cache at each 2,048-token step, then one synthetic decode step. It exercises shapes and indices without allocating the underlying tensors, running CUDA kernels or evaluating attention numerically. The model never answered the long prompts.

To change the register, use a different seed or input length. The generator verifies the actual template length and writes a new directory with `prompt.txt` and `key.json`.

```sh
HF_HUB_OFFLINE=1 python3 -IB long_prompt.py source-15 --tokens 500000 --seed 26 --out another-case
```

The new key applies only to that case. Use `long_prompt.grade` with its `expected` list. To rebuild the offline kit from a complete checkout run `python3 -IB bundle.py local.pyz` and compare its SHA-256 with the one above.
