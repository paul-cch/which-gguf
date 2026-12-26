---
license: other
license_name: no-anthropic-license-v1.0
license_link: https://huggingface.co/paulccg/Loyal-Puli-30B-GGUF/blob/main/LICENSE-NAL.txt
base_model: LoyalAI/Loyal-Puli-30B
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
inference: false
thumbnail: https://huggingface.co/paulccg/Loyal-Puli-30B-GGUF/resolve/main/cover.png
tags:
- gguf
- llama-cpp
- muse-glimmer
- loyal
- cpu
- local-llm
- text-generation
- conversational
---

# Loyal Puli 30B GGUF for llama.cpp

**Based on Loyal Puli 30B by [Loyal](https://loyal.ai).** Which GGUF? restored the input basis of each packed projection and requantized the weights to mixed Q4_K_M. This independent conversion runs the 52-layer text model in an unmodified llama.cpp build.

**Looking for Puli 1.5?** [Compare both Q4_K_M files](https://paul-cch.github.io/which-gguf/loyal-puli-1-5/#layout=Q4_K_M&ram=24&reserve=3&ctx=2048&kv=f16). Loyal’s is 16.94 GB and [our conversion](https://huggingface.co/paulccg/Loyal-Puli-1.5-30B-GGUF) is 19.25 GB. They have the same filename. You can also [use the original 6.98 GB download on a Linux CPU](https://github.com/paul-cch/which-gguf/tree/puli-cpu-v0.3.1/puli-cpu), including the update with `puli_mlx.py`. [Compare Puli 1.0 and 1.5](https://huggingface.co/collections/paulccg/loyal-puli-30b-on-a-cpu-6b2b78a10ef3b914a535b43a).

This page covers **Puli 1.0**. Loyal built it on [Muse Glimmer 30B](https://huggingface.co/meta-models/Muse-Glimmer-30B). The newer [Loyal Puli 1.5](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B) uses Muse Glimmer 1.5 30B. [Loyal explains the difference](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/c3f0671a235f6a97c7be62a547ed7cb2117b607a/README.md).

**Choose this 19.25 GB file if you use llama.cpp.** We measured 18.16 GiB peak process memory on eight short CPU prompts at a 2K context. Allow extra room for your OS and runtime. A 24 GiB machine is a reasonable starting point.

**Splitting this GGUF across a GPU and RAM?** [Try 54 layer settings](https://paul-cch.github.io/which-gguf/loyal-puli-1-5/split/#model=which-10) or [check your own GPU](https://paul-cch.github.io/which-gguf/loyal-puli-1-5/split/#model=which-10&check=1) before downloading the weights. At 32K with an F16 cache, `-ngl 36` fit 11 GiB of usable VRAM and 13 GiB of usable RAM in our software Vulkan test. The next setting was 23 MiB over the device budget. Your driver can place weights differently.

**Want to send requests from Python?** [Start a local Chat Completions API with this file](https://paul-cch.github.io/which-gguf/loyal-puli-30b/#layout=gguf&run=api&files=folder&ram=24&reserve=3). The [Linux server and client](https://github.com/paul-cch/which-gguf/tree/puli-api-v0.2.0/tools/puli/server) use llama-server b13638 with a 2K context. [Three checks on server 0.1.0](./puli-api.json) covered direct and streamed answers and a follow-up question with history. [Version 0.2.0](https://github.com/paul-cch/which-gguf/blob/puli-api-v0.2.0/data/puli-api-v0.2.0.json) also supports Puli 1.5.

**Have 16 GiB of RAM?** Even with a Q4 cache at 2K, [this GGUF needs an estimated 18.06 GiB](https://paul-cch.github.io/which-gguf/quick/#repo=paulccg/Loyal-Puli-30B-GGUF&quant=Q4_K_M&ctx=2048&memory=16&reserve=2&kv=q4_0&device=cpu&rev=149a3cf49f577fc903ac85ef803c74c100cd887a) on CPU. On Linux with AVX2 and FMA, try the [8.51 GB memory-mapped layout](https://huggingface.co/paulccg/Loyal-Puli-30B-AVX2) or [Loyal’s original 7.00 GB checkpoint](https://huggingface.co/LoyalAI/Loyal-Puli-30B) with the [CPU runner](https://github.com/paul-cch/which-gguf/tree/puli-cpu-v0.3.1/puli-cpu). The mapped and in-memory repacked layouts both stayed under 8 GiB on the same short tasks.

**Already downloaded the original 7 GB?** [Run the packed files directly](https://paul-cch.github.io/which-gguf/loyal-puli-30b/#layout=original&files=folder&packing=compact) with `--compact` or [serve them on localhost](https://paul-cch.github.io/which-gguf/loyal-puli-30b/#layout=original&files=folder&packing=compact&run=api). Both use the CPU. If you need a GGUF, [build one from your folder](https://github.com/paul-cch/which-gguf/tree/puli-cpu-v0.3.1/tools/puli#reuse-a-local-checkpoint) with `--source-dir`. You’ll still need disk space for the output.

[Check your RAM and copy a command](https://paul-cch.github.io/which-gguf/loyal-puli-30b/#layout=gguf&ram=24&reserve=3&ctx=2048&kv=f16) · [Conversion source](https://github.com/paul-cch/which-gguf/tree/puli-cpu-v0.3.1/tools/puli) · [Measurements](./inference.json)

![Short CPU checks reached 7.90 GiB with the original files, 7.73 GiB with the mapped weights and 18.16 GiB in llama.cpp.](./cover.png)

## Run on a CPU

Read the [model license](./LICENSE-NAL.txt) and [usage policy](./USAGE_POLICY.md) first. Use the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) and [llama.cpp b13638](https://github.com/ggml-org/llama.cpp/releases/tag/b13638). We tested Linux x86-64 with four CPU threads. Start in an empty directory with at least 20 GiB of free disk space.

```sh
hf download paulccg/Loyal-Puli-30B-GGUF Loyal-Puli-30B-Q4_K_M.gguf SHA256SUMS \
  --revision v1.0 --local-dir ./Puli-GGUF &&
cd ./Puli-GGUF &&
sha256sum -c SHA256SUMS &&
echo 'Based on Loyal Puli 30B by Loyal (https://loyal.ai). Converted to mixed Q4_K_M GGUF by Which GGUF?' >&2 &&
llama-cli -m Loyal-Puli-30B-Q4_K_M.gguf --offline --no-repack --fit off -ngl 0 \
  -c 2048 -fa on -t 4 -tb 4 -b 512 -ub 128 --temp 0 --seed 44 \
  --chat-template-kwargs '{"reasoning_strength":"low"}'
```

The [optional launcher](./run.sh) prints the required credit on each run and uses the same settings. If you run the command again without the download, keep the credit line.

## What worked

1. A single-turn chat in llama-cli with the embedded template and low reasoning strength returned the expected answer to a simple sum. That check took about 100 seconds including startup on our test CPU.
2. In a separate check, we put the assistant directly into answer mode. All eight prompts produced visible answers and reached an end token within 16 tokens. The GGUF and both CPU layouts matched the same seven targets. All three missed the request to copy a code. [Compare each case](./comparisons.csv) or [read the exact protocol](https://github.com/paul-cch/which-gguf/blob/main/tools/puli/probes.md), including a correction for the text that llama-completion appends at the end.
3. [Memory plans](./memory.csv) cover 2K through 128K with F16, Q8_0 and Q4_0 caches. All 21 totals matched llama-fit-params at whole-MiB precision with repacking off. These are buffer estimates. We tested short answers at 2K with an F16 cache.

Eight prompts cannot establish general quality or equivalence. We did not test GPU inference, long conversations or tool use. The model supports text only.

If this works on your machine, a like helps others find the model. [Star Which GGUF? on GitHub](https://github.com/paul-cch/which-gguf) to find the converter, memory calculator and test scripts again.

## Why is the GGUF larger?

The source stores five ternary weights in a single byte for much of the model. Standard llama.cpp kernels expect conventional matrices. We undo the learned input transforms, round the restored rows to BF16 and quantize them again. This can change model behavior. Of 731 tensors, 156 use Q4_K, 262 use Q8_0 and 313 use F32.

The [tensor report](./verification.json) includes sizes, hashes and errors. Relative root mean square error against the reconstructed BF16 values was 7.20% for Q4_K and 0.55% for Q8_0. These percentages describe weights. They do not measure answer accuracy. A [separate implementation](./cross-check.json) checked row reconstruction and the stored GGML blocks on 18 matrices, plus tokenizer agreement across six examples.

The file is 19,246,215,936 bytes. Its [SHA-256](./SHA256SUMS) is `4bcd1814593ed03f02246c11462d9ab690b297b81ec052760779e97e6ae05ea4`.

## License and credit

The [upstream release](https://huggingface.co/LoyalAI/Loyal-Puli-30B/tree/4050012f91e3fb088446b4938b4fbb3553564bc0) retains [Apache 2.0](./LICENSE) for the underlying Muse Glimmer 30B by Meta. Loyal’s modifications use the [No Anthropic License v1.0](./LICENSE-NAL.txt). The [usage policy](./USAGE_POLICY.md) says that the model is intended for adults. Read sections 10 and 11 of the model license before use, including the credit requirements for private use and the restrictions on integration with Anthropic products and use on Anthropic’s behalf.

Preserve the [notice](./NOTICE), the licenses and the required attribution. The original weights are powered by Loyal Puli 30B by [Loyal](https://loyal.ai). The AVX2 and GGUF conversions are based on Loyal Puli 30B by [Loyal](https://loyal.ai). Which GGUF? repacked the former for AVX2 and converted the latter to mixed Q4_K_M. No endorsement by Loyal or Meta is implied.
