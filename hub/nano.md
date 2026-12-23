---
title: Mistral 5 Nano GGUF checker
emoji: 🧰
colorFrom: green
colorTo: yellow
sdk: static
app_file: index.html
license: mit
short_description: Fix missing tools in llama.cpp and plan RAM up to 1M tokens
thumbnail: https://huggingface.co/spaces/paulccg/mistral-5-nano-gguf-check/resolve/main/cover.png
tags:
  - gguf
  - llama-cpp
  - nemochonk
  - mmproj
  - mistral-5
  - chat-template
  - tool-calling
  - local-llm
  - multi-token-prediction
  - kv-cache
datasets:
  - paulccg/which-gguf
models:
  - paulccg/NemoChonk-Nano-95B-A7B-Preview-mmproj-GGUF
  - mistralai/NemoChonk-Nano-95B-A7B-Preview
  - unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF
  - ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF
  - lmstudio-community/NemoChonk-Nano-95B-A7B-Preview-GGUF
  - magnitudedev/NemoChonk-Nano-95B-A7B-Preview-GGUF
  - Me-Daniel/NemoChonk-Nano-95B-A7B-Preview-GGUF
  - ox-ox/NemoChonk-Nano-95B-A7B-Preview-GGUF
  - Xylolabs/NemoChonk-Nano-95B-A7B-Preview-GGUF
  - superbolt-labs/NemoChonk-Nano-95B-A7B-Preview-GGUF
---

# Can Mistral 5 Nano see your tools?

If your local model ignores a function, check whether the function description reached the prompt. Seven of the 31 [NemoChonk Nano 95B A7B Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) builds we tested left it out. A 4,959-byte template from llama.cpp restored it. You can keep your weights.

[Open the checker](https://paul-cch.github.io/which-gguf/mistral-5-nano/) · [Save the whole page for offline use](https://huggingface.co/spaces/paulccg/mistral-5-nano-gguf-check/resolve/main/index.html?download=true) · [See the checksums](https://huggingface.co/spaces/paulccg/mistral-5-nano-gguf-check/blob/main/SHA256SUMS)

## Compare three vision files

[Open the image comparison](https://paul-cch.github.io/which-gguf/mistral-5-nano/?build=unsloth%2FUD-IQ2_XXS&ctx=4096&kv=f16&vision=7&cap=256#images) to see what the encoder adds to your plan. At a 256-token image limit, [Mixed](https://huggingface.co/paulccg/NemoChonk-Nano-95B-A7B-Preview-mmproj-GGUF) adds **1,122 MiB**, ggml-org Q8_0 adds 1,841 MiB and Unsloth BF16 adds 3,317 MiB. Select a chart or photo to compare the image vectors. All 28 tests used the same limit. Changing it updates the planned memory. We haven’t tested generated answers.

## Check a file or a server

1. Select the publisher and file, or drop your GGUF into the app. For split models choose the first file. The browser checks the size and up to 19 MiB of header data locally. It never uploads your file.
2. If the checker reports a missing template, extract [nemo-template.zip](https://huggingface.co/spaces/paulccg/mistral-5-nano-gguf-check/resolve/main/nemo-template.zip?download=true) beside your launch script. Add `--jinja --chat-template-file mistralai-NemoChonk.jinja` and restart the server from that directory.
3. To test your server, download [nemo-check.pyz](https://huggingface.co/spaces/paulccg/mistral-5-nano-gguf-check/resolve/main/nemo-check.pyz?download=true). With Python 3.10 or later, run the command below on the same machine. Change the port if needed.

```sh
python3 -I nemo-check.pyz --port 8080 --quick
```

Omit `--quick` for all 160 requests. The checker uses only the local server’s chat template and tokenization endpoints. It never asks the model to generate an answer or call a tool. To check a file without running a server, use `python3 -I nemo-check.pyz --model first.gguf`. Add `--full-hash` to distinguish two files with the same header and size.

## What changed?

For the question “What’s the temperature in Lisbon in Celsius?”, the fallback prompt took 27 tokens. The Mistral prompt took 114 and included the weather function and reasoning setting. The seven affected builds came from [one Xylolabs revision](https://huggingface.co/Xylolabs/NemoChonk-Nano-95B-A7B-Preview-GGUF/tree/34620bd5bb17acf74fd73ffdcd99f38c95f44867). The other 24 already matched the reference.

| Exact input token matches on llama.cpp b13638 | Default | With the stock template |
| --- | ---: | ---: |
| 24 files with an embedded template | 3,840 / 3,840 | 3,840 / 3,840 |
| 7 files without one | 0 / 1,120 | 1,120 / 1,120 |

We compared 40 synthetic histories at four effort settings against mistral-common 1.13.1. The default matched high, giving 120 distinct expected token sequences. The test stops at model input. It cannot tell you whether generation will produce a valid call.

The [RAM calculator](https://paul-cch.github.io/which-gguf/mistral-5-nano/#memory) covers 28 builds up to 1,048,576 tokens, three KV formats, optional drafting and eight vision projectors. Three Magnitude text builds and one projector failed to load for CPU planning on b13638. The app distinguishes those failures from the prompt results. Leave space for the OS and runtime.

[Original test protocol](https://github.com/paul-cch/which-gguf/blob/0500ed1b1ce60913f18cb46864bab73941bd5e0b/tools/nemo/prompts.md) · [9,920 comparisons](https://huggingface.co/datasets/paulccg/which-gguf/viewer/nemo_prompts/test) · [Source and reproduction](https://github.com/paul-cch/which-gguf/tree/main/tools/nemo) · [Find another GGUF](https://huggingface.co/spaces/paulccg/which-gguf)

This independent static tool contains no model weights and hosts no inference. The checker code is MIT licensed. The downloads include the original notices for [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098/models/templates/mistralai-NemoChonk.jinja) and [Mistral](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/001e8a39c5a0559a4da5683056bcc5547f0a2a18/LICENSE.md). Review the model terms before downloading weights, especially if you run a model hosting service or your organization has annual revenue over US$1 billion.
