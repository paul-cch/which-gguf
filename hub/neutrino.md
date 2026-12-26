---
base_model: FermionResearch/Neutrino-2
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
license: other
license_name: fermion-community-license-1.1
license_link: LICENSE.md
tags:
  - gguf
  - llama-cpp
  - neutrino-2
  - fermion-research
  - inkling2-loop
  - mixture-of-experts
  - cpu
  - gpu-offload
  - quantization
  - reasoning
---

# Neutrino-2 Q5_0 for llama.cpp

[Check RAM and VRAM](https://paul-cch.github.io/which-gguf/neutrino-2/) · [Download GGUF](https://huggingface.co/paulccg/Neutrino-2-GGUF/resolve/main/Neutrino-2-Q5_0.gguf) · [Convert it yourself](https://github.com/paul-cch/which-gguf/tree/neutrino-fit-v1.0.0/tools/neutrino#rebuild-the-conversion) · [Test results](https://github.com/paul-cch/which-gguf/tree/neutrino-fit-v1.0.0/data/neutrino-2)

This is an independent conversion of [Neutrino-2 by Fermion Research](https://huggingface.co/FermionResearch/Neutrino-2). It runs on a Linux CPU with stock [llama.cpp b13638](https://github.com/ggml-org/llama.cpp/releases/tag/b13638). I tested `llama-cli` and `llama-server`. I haven’t tested CUDA or long-context quality.

Powered by Neutrino, Fermion Research

**The file is 18.65 GB.** The original [4.80 GB server file](https://huggingface.co/FermionResearch/Neutrino-2#files) uses Fermion’s compression. This GGUF expands it into formats that stock llama.cpp understands. For a supported 16 GB Mac, I’d use Fermion’s 4.84 GB Mac file. On Linux, you can also use [my 5.23 GB Trellis conversion](https://huggingface.co/paulccg/Neutrino-2-Trellis) with a custom AVX2 CPU build or [Daniel Oliveira’s Vulkan port](https://github.com/danslo/neutrino2-vulkan/tree/b2f73316b31148bb974b6c102c0ff1600ea58b9e).

**How much RAM at 8K?** With F16 cache, the text buffers need an estimated [18.00 GiB for this Q5_0 file](https://paul-cch.github.io/which-gguf/quick/#repo=paulccg/Neutrino-2-GGUF&quant=Q5_0&ctx=8192&memory=24&reserve=4&kv=f16&device=cpu&rev=8aaeaf1a9100830f8331da4108bc4924cbe7ecd7) and [5.51 GiB for Trellis](https://paul-cch.github.io/which-gguf/neutrino-cpu/#ram=20&ctx=8192&key=f16&val=f16&file=packed). Leave extra room for loading and the rest of the system. [Which GGUF? on GitHub](https://github.com/paul-cch/which-gguf) has the build scripts and memory calculator.

## Run on a Linux CPU

Read the [Fermion Community License 1.1](LICENSE.md) before downloading. The GGUF takes 17.37 GiB on disk. At 2,048 positions, `llama-fit-params` estimated 18,239 MiB for the CPU model, context and compute buffers. Leave room for the rest of the system. Memory mapping can be very slow when weights keep getting evicted.

```sh
hf download paulccg/Neutrino-2-GGUF Neutrino-2-Q5_0.gguf --local-dir .
llama-cli --offline -m ./Neutrino-2-Q5_0.gguf -ngl 0 --device none --fit off \
  --no-warmup --no-repack --load-mode mmap -np 1 -c 2048 -b 512 -ub 128 -fa on \
  -ctk f16 -ctv f16 -t 2 -tb 2 --reasoning off \
  --chat-template-kwargs '{"add_generation_prompt":false}' \
  --simple-io --single-turn --temp 0 --seed 42 -n 128 -p 'What is 17 + 25? Reply with just the number.'
```

I got `42`. For interactive chat, remove the last line and the backslash before it. The optional [run.sh](run.sh) helper includes the same settings. Use `bash run.sh --verify` to check the file digest or `bash run.sh --server` to listen on `127.0.0.1:8080`.

## Empty replies or a stray end marker

Keep **both** `--reasoning off` and `--chat-template-kwargs '{"add_generation_prompt":false}'` on b13638 for short answers. The template option helps llama.cpp recognise the start of the reply. The actual input still includes the assistant header.

With [thinking off alone](smoke.json), seven answers included a literal `<|end_message|>` and the streamed answer was empty. Adding `--chat-template-kwargs '{"add_generation_prompt":false}'` gave eight exact matches, including the stream. I used seven short questions and repeated the addition with streaming enabled. These are checks of the conversion and the chat interface. Fermion’s benchmark scores apply to the original release.

[Why the flag works](https://github.com/paul-cch/which-gguf/tree/neutrino-fit-v1.0.0/tools/neutrino#empty-replies) · [Real server responses](direct.json) · [Synthetic parser test](parser.txt)

## Split RAM and VRAM

Try the [125 KB planner](https://github.com/paul-cch/which-gguf/releases/download/neutrino-fit-v1.0.0/neutrino-fit.pyz) **before** downloading the GGUF. Check the [SHA-256](https://github.com/paul-cch/which-gguf/releases/download/neutrino-fit-v1.0.0/SHA256SUMS). It needs Python 3.10+ and a local `llama-fit-params`. Replace `CUDA0` with a device from the first command. Save the JSON to a new file.

```sh
llama-fit-params --list-devices
python3 -I neutrino-fit.pyz --device CUDA0 --n-cpu-moe 0..24 --json > fit.json
```

[Open fit.json](https://paul-cch.github.io/which-gguf/neutrino-2/#local) to compare the 25 placements and copy a command. The viewer reads it locally. The planner uses a sparse file with the tensor dimensions and types. It runs no inference. Allow extra headroom for loading and generation.

**Why does `-ngl 24` move so little?** Neutrino-2 stores 24 blocks and reuses the middle 12 three times, for 48 passes. In an [Apple M3 plan](mac.json) with b13368, `-ngl 24` and `-ngl 25` each put 467 MiB of weights on Metal. At 26 that grew to 1,164 MiB. On a discrete GPU the split can differ. The [63 CPU plans](cpu-fit.csv) cover 2K to 128K positions.

## Conversion and terms

I used [Daniel Oliveira’s decoder](https://github.com/danslo/neutrino2-vulkan/blob/b2f73316b31148bb974b6c102c0ff1600ea58b9e/convert_neutrino2_to_gguf.py) and [Fermion’s server weights](https://huggingface.co/FermionResearch/Neutrino-2/tree/8b242b071c7ff77d34a57c42deb4450d36ce7c27). I kept the original repository tokenizer and chat template, converted the experts to Q5_0, attention and vocabulary matrices to Q8_0 and smaller tensors to F32. There is no speculative head, Fermion runtime or Fermion-KV. Requantization can affect answers.

[Decoder comparisons](compared.json) · [704 tensor records](conversion.json) · [Block audit](audit.json) · [SHA256SUMS](SHA256SUMS)

The GGUF and its recipients remain subject to the [Fermion Community License 1.1](LICENSE.md). Check commercial eligibility, registration and restrictions on using the model or outputs to improve other language models. Fermion Research based Neutrino-2 on [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) by Thinking Machines Lab. See [NOTICE](NOTICE), [the original Apache 2.0 license](LICENSE-APACHE-2.0.txt) and [my changes](CHANGES.txt).
