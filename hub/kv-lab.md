---
title: KV Cache Lab · F16, Q8 and Q4 in llama.cpp
emoji: 🧪
colorFrom: green
colorTo: purple
sdk: static
app_file: index.html
license: mit
short_description: Try a smaller KV cache on your own sentence in the browser
thumbnail: https://huggingface.co/spaces/paulccg/kv-cache-lab/resolve/main/preview.png
models:
  - unsloth/SmolLM2-135M-Instruct-GGUF
  - HuggingFaceTB/SmolLM2-135M-Instruct
tags:
  - kv-cache
  - quantization
  - llama-cpp
  - gguf
  - webassembly
  - smollm2
  - local-inference
  - educational
---

# Can a smaller KV cache change the answer?

**The goalkeeper watched the ___ rise into the air.** Try “ball” and “crowd”. With SmolLM2 135M and Q4_K_M weights, the ending favors “ball” with F16 or Q8 cache. When we switch the cache to Q4, the ending favors “crowd”.

[Open this example](https://paul-cch.github.io/which-gguf/kv-lab/#n=30&w=q4) · [See a Q8 change](https://paul-cch.github.io/which-gguf/kv-lab/#n=40&w=q4) · [Compare the scores](https://huggingface.co/spaces/paulccg/kv-cache-lab/blob/main/scores.csv)

## Try a sentence

1. Start with one of 64 saved examples. These need no model download.
2. Enter a short opening, two possible choices and the words that follow them. Use a short ending that makes sense after either choice.
3. Choose a model file. The first run loads a 3.6 MB browser engine. You can download the weights from Hugging Face or open a matching GGUF you already have.

The model runs inside this tab. The app sends neither your sentence nor your local weights to a server. We check the file digest before loading it. To release the memory, unload the model or close the tab.

[Unsloth’s two conversions](https://huggingface.co/unsloth/SmolLM2-135M-Instruct-GGUF/tree/9e6855bc4be717fca1ef21360a1db4b29d5c559a) take 105.5 MB for Q4_K_M and 93.5 MB for Q3_K_M. Allow several hundred MB of free memory. Use a recent browser with WebAssembly SIMD and exception support.

## Read the result

The model scores the same ending after two different prefixes. The bars show the two likelihoods scaled to sum to 100%. A higher score means the model gave the ending a higher probability after that choice. It can still favor a wrong answer.

With Q4_K_M weights, switching from F16 to Q4 changed **8 of 64 picks in the browser** and **10 of 64 on Linux AVX2**. The browser and native builds can disagree even with F16. These are hand-written examples with no answer key. We chose the shortcuts after scoring them.

The memory figure covers llama.cpp’s context allocation at 256 positions. It leaves out weights, compute buffers and the browser. Use [Which GGUF?](https://huggingface.co/spaces/paulccg/which-gguf) to plan memory for a full model.

[Source and reproduction](https://github.com/paul-cch/which-gguf/tree/main/tools/cache_study/browser) · [1,267 scored questions on Qwen4](https://github.com/paul-cch/which-gguf/blob/main/tools/cache_study/batching.md) · [Engine licenses](https://huggingface.co/spaces/paulccg/kv-cache-lab/blob/main/engine-licenses.txt)

Built with [llama.cpp b13638](https://github.com/ggml-org/llama.cpp/tree/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4) and Emscripten 7.0.5. [SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) is by Hugging Face. Its weights are under Apache 2.0 and are fetched separately.
