# Neutrino-2 Q5_0 on stock llama.cpp

[Run it](../../tools/neutrino/) · [GGUF](https://huggingface.co/paulccg/Neutrino-2-GGUF) · [Plan a CPU and GPU split](https://paul-cch.github.io/which-gguf/neutrino-2/)

These checks cover an independent 18.65 GB conversion of [Neutrino-2 by Fermion Research](https://huggingface.co/FermionResearch/Neutrino-2/tree/8b242b071c7ff77d34a57c42deb4450d36ce7c27). I tested generation on a Linux CPU with [llama.cpp b13638](https://github.com/ggml-org/llama.cpp/releases/tag/b13638). I haven’t tested CUDA, long prompts or the upstream benchmarks.

Powered by Neutrino, Fermion Research

For the [5.23 GB Trellis conversion](https://huggingface.co/paulccg/Neutrino-2-Trellis), see [the separate packed measurements](packed/), [build instructions](../../tools/neutrino/packed/) and [CPU comparison](https://paul-cch.github.io/which-gguf/neutrino-cpu/).

## What the chat server returned

With `--reasoning off`, the first answer was `42<|end_message|>`. Streaming the same question returned an empty string. Adding `--chat-template-kwargs '{"add_generation_prompt":false}'` gave eight exact matches, including the stream.

```sh
--reasoning off --chat-template-kwargs '{"add_generation_prompt":false}'
```

| Check | Expected | [Thinking off](smoke.json) | [Also set the template option](direct.json) |
| --- | --- | --- | --- |
| Addition | `42` | Extra marker | Exact |
| Capital of Japan | `Tokyo` | Extra marker | Exact |
| Copy a code | `K7Q9` | Extra marker | Exact |
| Read a JSON field | `tern` | Extra marker | Exact |
| Previous turn | `Paris` | Extra marker | Exact |
| Triangle in Spanish | `3` | Extra marker | Exact |
| Smallest digit | `3` | Extra marker | Exact |
| Addition, streamed | `42` | Empty | Exact |

These are seven different questions. The last request repeats the addition with streaming enabled. The harness strips surrounding whitespace. “Extra marker” means the expected text followed by the literal `<|end_message|>`. It counts as a mismatch. The reports retain counts and SHA-256 digests of the trimmed text. To check the table, run this from the repository root with Python 3.10+.

```sh
python3 tools/neutrino/answers.py data/neutrino-2/smoke.json data/neutrino-2/direct.json
```

Both runs used the same GGUF, 2,048 positions, two CPU threads, greedy decoding and at most 12 generated tokens per answer. Before each run I checked the prompt bytes and token IDs from `/apply-template` and `/tokenize` against [Transformers and Tokenizers](../../tools/neutrino/references.json). All eight matched. The [questions and expected strings](../../tools/neutrino/prompts.py) are public.

The second run also sent the 49 input IDs for addition directly to `/completion`. It generated `68872` (the text `42`), `200010` (end of message) and `200006` (end of sampling). This separate request tests the model without the chat response parser. The [synthetic parser test](parser.txt) feeds hand-written token fragments through the real b13638 parser. It explains the missing 33-byte prefix without running inference. [Reproduce both checks](../../tools/neutrino/#empty-replies).

The server used memory mapping under a tight Linux memory limit. Evicted weights had to be read again. Use the planner for memory estimates. Peak resident memory and timings in these runs reflect paging and competing workloads.

## What the memory figures mean

At 8,192 positions with F16 keys and values the CPU planner reported 17,772 MiB for weights, 459 MiB for context and 197 MiB for compute. The total was **18,430 MiB**. Each column rounds down separately.

| File | How to read it |
| --- | --- |
| [cpu-fit.csv](cpu-fit.csv) | `llama-fit-params` with the full file on Linux x86-64, CPU only, 63 settings. The viewer shows these integer MiB. |
| [cpu-one-output.csv](cpu-one-output.csv) | [C API](../../tools/planner.cpp) with one output per sequence, in bytes. Same weights and context after rounding. It reserves less compute space. |
| [Mac](mac.json) · [Experts](macExperts.json) · [Long context](macLong.json) | 28 plans on an Apple M3 with b13368 and a sparse sizing file. Count all rows together for unified memory. |
| [Vulkan](vk.json) · [Experts](vkExperts.json) · [Cache](vkCache.json) | 23 plans using Mesa software Vulkan with b13638 and the same sizing file. The 128 MiB storage buffer limit affects placement. |

The CPU files cover seven context lengths and all nine combinations of F16, Q8_0 and Q4_0 keys and values. The [small planner](../../tools/neutrino/#check-your-machine-first) offers four combinations. I compared those 28 CPU plans with the full file. Every row matched. Check your own GPU. A plan describes allocations and cannot tell you whether inference will run or how fast it will be.

To reproduce the first F16 example, put the GGUF in your current directory and use a trusted Linux b13638 build.

```sh
llama-fit-params --offline --fit-print on --log-jsonl -m ./Neutrino-2-Q5_0.gguf \
  -dev none -ngl 0 -c 8192 -ctk f16 -ctv f16 -fa on -b 512 -ub 128 -t 2
```

## What changed in the weights

[Daniel Oliveira’s decoder](https://github.com/danslo/neutrino2-vulkan/tree/b2f73316b31148bb974b6c102c0ff1600ea58b9e) expands Fermion’s compressed weights. The [converter](../../tools/neutrino/#rebuild-the-conversion) then uses Q5_0 for 6,144 expert matrices, Q8_0 for attention and vocabulary matrices and F32 for the smaller tensors. Quantizing the expanded weights again is lossy.

1. [Before requantization](compared.json) I compared all 200,058 rows of each vocabulary table, 30 attention matrices and ten expert samples across the five bit rates with Fermion’s CPU decoder.
2. [The conversion log](conversion.json) contains the source revision, file and header digests and 704 tensor records. The converter reads each tensor back. Its row samples estimate quantization error.
3. [The separate audit](audit.json) covers all 510 F32 tensors and compares 18,870 quantized blocks with both GGML C and gguf-py. The blocks come from the start, middle and end of each expert matrix and Q8_0 tensor.

The [Fermion Community License 1.1](LICENSE.md) applies to the model and its derivatives. See [Fermion’s notice](NOTICE), [the original Apache 2.0 license](LICENSE-APACHE-2.0.txt) and [the conversion notice](CHANGES.txt).
