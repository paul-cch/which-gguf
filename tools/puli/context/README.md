# Why does Puli 1.5 say 131K when Glimmer says 1M?

**Use an explicit reply cap with Loyal’s packed CUDA runner.** In the revision checked on 24 December 2026, omitting `--max-tokens` asks for **13 GiB** of BF16 key and value storage on the first prompt, even for a four-word question. With `--max-tokens 512` the same question needs **8.49 MiB** for those tensors. You still need memory for weights, local attention and temporary buffers.

Powered by Loyal Puli 1.5 by [Loyal](https://loyal.ai). Powered by Loyal Puli 30B by [Loyal](https://loyal.ai). This is an independent check.

**What about 1M?** [Puli returned three codes in order from 99,980 records](long.md#four-retrieval-tests-on-an-a100). PyTorch peaked at 21.242 GB on an A100. We tested one prompt per length. [Try fresh codes or compare the token counts](https://paul-cch.github.io/which-gguf/recall/).

## What the two limits mean

1. **131,072** is the length [Loyal advertises](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/blob/a3a0fa4d2e87904e685058327d790f532a07efcf/README.md#L26) and sets in its [vLLM example](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/blob/a3a0fa4d2e87904e685058327d790f532a07efcf/README.md#L146). Its [description of the packed runner](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/blob/a3a0fa4d2e87904e685058327d790f532a07efcf/README.md#L114) also mentions this limit.
2. **1,048,576** is the value of `text_config.max_position_embeddings` in [Puli 1.5](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/blob/a3a0fa4d2e87904e685058327d790f532a07efcf/config.json#L130) and [Meta’s Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/config.json#L130). The two configuration files match byte for byte. [Loyal’s `chat.py`](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/blob/a3a0fa4d2e87904e685058327d790f532a07efcf/chat.py#L62-L65) uses this larger number when you omit the cap.

The files don’t explain why Loyal chose 131K. Stay within the advertised length unless you have tested your own task beyond it. The configuration alone says nothing about answer quality there.

## What changes with a reply cap?

“Why does ice float?” took 157 tokens in Puli 1.5 after applying the chat template with low reasoning effort and the date fixed to 24 December 2026. For one sequence, [`streaming.py`](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/blob/a3a0fa4d2e87904e685058327d790f532a07efcf/streaming.py#L55-L68) creates two tensors per full-attention layer with shape `[1, total_positions, 2, 128]` on the first prefill step.

| Reply cap | Prompt + reply budget | Full-attention BF16 cache |
|---:|---:|---:|
| 256 | 413 | 5.24 MiB |
| 512 | 669 | 8.49 MiB |
| 2,048 | 2,205 | 27.99 MiB |
| 130,915 | 131,072 | 1.625 GiB |
| Omitted | 1,048,576 | 13 GiB |

Each position costs 13 layers × 2 tensors × 2 KV heads × 128 values × 2 bytes = **13,312 bytes**. A cap limits the space reserved even if generation stops early. Reducing `--prefill` changes the chunk size and leaves this part of the allocation unchanged. The other 39 layers use a sliding window. [The original Puli](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/c3f0671a235f6a97c7be62a547ed7cb2117b607a/config.json) has a smaller configured limit. Omitting the cap there gives 1.625 GiB.

With the complete Puli 1.5 repository in `Puli1.5` and [Loyal’s CUDA dependencies](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B#run-it-packed-on-cuda) installed, try this from the parent directory.

```sh
printf '%s\n' 'Powered by Loyal Puli 1.5 by Loyal (https://loyal.ai).' >&2
python3 Puli1.5/chat.py 'Why does ice float?' --strength low --max-tokens 512
```

## Reproduce the shapes on CPU

[The check](measure.py) ran with [PyTorch meta tensors](https://docs.pytorch.org/docs/2.16/meta.html). They record shapes and dtypes without allocating the underlying data. The test ran the upstream budget calculation and first cache step on an empty BF16 model. It checked the shapes of all 104 cache tensors in each of [ten cases](results.json). It did **no inference**. It cannot establish peak GPU memory, CUDA compatibility, long-context accuracy or how other runtimes allocate memory.

Read Loyal’s [license](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/blob/a3a0fa4d2e87904e685058327d790f532a07efcf/LICENSE-NAL.txt) and [usage policy](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/blob/a3a0fa4d2e87904e685058327d790f532a07efcf/USAGE_POLICY.md) first. Use a fresh Python 3.12 environment on Linux. Run these commands from this directory. The downloads select code, tokenizers and metadata only. No weights are needed.

```sh
python3 -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0
python3 -m pip install transformers==5.27.1 huggingface_hub==2.8.0
set -- config.json chat.py streaming.py SHA256SUMS LICENSE-NAL.txt \
  tokenizer.json tokenizer_config.json chat_template.jinja
hf download LoyalAI/Loyal-Puli-1.5-30B "$@" \
  --revision a3a0fa4d2e87904e685058327d790f532a07efcf --local-dir source-15
hf download LoyalAI/Loyal-Puli-30B "$@" \
  --revision c3f0671a235f6a97c7be62a547ed7cb2117b607a --local-dir source-10
hf download meta-models/Muse-Glimmer-1.5-30B config.json \
  --revision 4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa --local-dir base
HF_HUB_OFFLINE=1 python3 -IB measure.py --puli15 source-15 --puli10 source-10 \
  --base-config base/config.json --output measured.json
diff -u results.json measured.json
```

Review the two upstream scripts before running the check. It verifies each checksum list against a pinned digest, reads the verified bytes once and executes only `Stream.__init__`, `Stream._step` and three assignments from `chat.py`. Transformers reads the verified tokenizer files from a temporary directory. To check Puli 1.5 alone, skip the Puli 1.0 download, omit `--puli10 source-10` and compare the first case only.
