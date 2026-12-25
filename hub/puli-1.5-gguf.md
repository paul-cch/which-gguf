---
license: other
license_name: no-anthropic-license-v1.0
license_link: https://huggingface.co/paulccg/Loyal-Puli-1.5-30B-GGUF/blob/main/LICENSE-NAL.txt
base_model: LoyalAI/Loyal-Puli-1.5-30B
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
inference: false
thumbnail: https://huggingface.co/paulccg/Loyal-Puli-1.5-30B-GGUF/resolve/main/cover.png
tags:
- gguf
- llama-cpp
- muse-glimmer
- loyal
- cpu
- local-llm
- conversational
---

# Loyal Puli 1.5 30B GGUF for llama.cpp

**Based on Loyal Puli 1.5 by [Loyal](https://loyal.ai).** Which GGUF? restored the packed projections and quantized them to mixed Q4_K_M. This independent conversion runs the 52-layer text model in stock llama.cpp.

**Choose this 19.25 GB file for llama.cpp.** At a 2K context with an F16 cache, the CPU planner allocates 18.13 GiB for weights, cache and compute buffers. A 24 GiB machine leaves room for the rest of the process and your OS.

[Check your RAM and copy a command](https://paul-cch.github.io/which-gguf/loyal-puli-1-5/#layout=gguf&ram=24&reserve=3&ctx=2048&kv=f16) · [Identify a local Puli file](https://paul-cch.github.io/which-gguf/loyal-puli-1-5/)

**Already have [Loyal’s original](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B)?** On Linux with AVX2 and FMA, you can [use the 6.98 GB download directly](https://github.com/paul-cch/which-gguf/tree/puli-cpu-v0.2.0/puli-cpu) or [open the CPU notebook](https://colab.research.google.com/github/paul-cch/which-gguf/blob/puli-cpu-v0.2.0/puli-cpu/quickstart-1.5.ipynb). The packed CPU runner needs neither CUDA nor PyTorch.

## Run the GGUF on a CPU

Read the [license](./LICENSE-NAL.txt) and [usage policy](./USAGE_POLICY.md) first. Use the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) and put [llama-cli b13638](https://github.com/ggml-org/llama.cpp/releases/tag/b13638) on your path.

```sh
hf download paulccg/Loyal-Puli-1.5-30B-GGUF Loyal-Puli-1.5-30B-Q4_K_M.gguf run.sh SHA256SUMS \
  --revision v1.0 --local-dir Puli-GGUF &&
cd Puli-GGUF && sha256sum -c SHA256SUMS && bash run.sh
```

[The launcher](./run.sh) prints the required credit, selects the CPU and uses four threads, a 2,048-token context and low `reasoning_effort`. Use `bash run.sh` for later sessions. Set `PULI_GGUF` if you move the file. The [first Puli model](https://huggingface.co/paulccg/Loyal-Puli-30B-GGUF) uses a different chat template.

![The CPU runner uses the original 6.98 GB download. The llama.cpp GGUF is 19.25 GB.](./cover.png)

## What I checked

1. **Eight short prompts.** In [one CPU batch](./inference-batch.json) with llama.cpp b13638, all eight answers ended within 16 tokens. Seven matched the targets. The model missed a request to copy `K7Q9`. I used greedy decoding, two threads, a shared prefix and direct answers. The test did not evaluate long conversations, tool use or reasoning quality.
2. **Template and tokenizer.** On the finished GGUF, [llama-server and the reference template](./template-check.json) produced the same token IDs for all eight inputs. A [separate check](./cross-check.json) matched 93 token IDs on six multilingual and code examples.
3. **Weights.** I checked all [731 tensors](./verification.json), then reconstructed 198 selected rows in 18 matrices independently. The 156 Q4_K feed-forward matrices had 7.41% relative weight RMSE against the restored BF16 rows. The other 262 matrices used Q8_0 and had 0.55% relative weight RMSE. The 313 normalization vectors use F32. These errors describe the weights. They cannot predict answer accuracy.

Loyal stores up to five ternary weights per byte. To use standard llama.cpp operations, the [converter](https://github.com/paul-cch/which-gguf/tree/puli-cpu-v0.2.0/tools/puli) reverses the input rotation, restores the learned scales and quantizes the matrices again. This adds error and explains the larger download. Loyal’s published benchmark scores apply to the original model.

## Choosing a context

| Context | Planned CPU buffers with F16 cache |
|---:|---:|
| 2,048 | 18.13 GiB |
| 8,192 | 18.21 GiB |
| 32,768 | 18.53 GiB |
| 131,072 | 19.77 GiB |

[All 24 plans](./memory.csv) cover F16, Q8_0 and Q4_0 caches with one sequence, Flash Attention, 512 batch tokens and a 128-token microbatch. The figures exclude other process memory. [Loyal advertises 131K](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B), while the [configuration](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/blob/a3a0fa4d2e87904e685058327d790f532a07efcf/config.json) specifies 1,048,576 positions. The 256K entries only show what the allocator reserved. I tested short prompts at 2K on a Linux CPU. GPU and Mac performance remain untested.

**Using the original packed weights on CUDA?** [Check the reply cap](https://paul-cch.github.io/which-gguf/loyal-puli-1-5/#cuda). On a 157-token prompt, `--max-tokens 512` brings full-attention KV storage down from 13 GiB to 8.49 MiB in Loyal’s `chat.py`. I [checked the tensor shapes on CPU](https://github.com/paul-cch/which-gguf/tree/486013202b7d4eabe46e5c37cbf730103706e8c7/tools/puli/context). The table above covers the separate llama.cpp runtime.

**[One million tokens on the original packed model](https://paul-cch.github.io/which-gguf/recall/)**. Puli returned three codes in order from a synthetic list in 19 min 7 s on one A100. Peak PyTorch allocation reached 21.242 GB. This test used Loyal’s CUDA runner. Keep this GGUF within the advertised 131,072 positions.

## File and license

The [GGUF](./Loyal-Puli-1.5-30B-Q4_K_M.gguf) contains 19,246,222,336 bytes. Its [SHA-256](./SHA256SUMS) is `e2facde3d545aa7b9bd8fb0ffd5a12373305f22f6480f3cb7f8b26c5d4f8d189`.

The [original checkpoint](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/tree/a3a0fa4d2e87904e685058327d790f532a07efcf) is powered by Loyal Puli 1.5 by [Loyal](https://loyal.ai). Meta’s Muse Glimmer 1.5 30B base retains [Apache 2.0](./LICENSE). Loyal’s modifications use the [No Anthropic License v1.0](./LICENSE-NAL.txt). Keep the [notice](./NOTICE), licenses and model credit. Section 10 requires attribution, including on private runs. Section 11 restricts integration with Anthropic products and use of the weights and outputs. The model is for adults. Neither Loyal nor Meta endorses this conversion.

If the conversion helped, like this model on the Hub or [star Which GGUF?](https://github.com/paul-cch/which-gguf) to find the scripts and memory guides again.
