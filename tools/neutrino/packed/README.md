# Run Neutrino-2 on a Linux CPU

[Check RAM](https://paul-cch.github.io/which-gguf/neutrino-cpu/) · [5.23 GB model](https://huggingface.co/paulccg/Neutrino-2-Trellis) · [Linux package](https://github.com/paul-cch/which-gguf/releases/tag/neutrino-cpu-v1.0.0) · [Results](../../../data/neutrino-2/packed/)

This independent build runs a packed conversion of [Neutrino-2 by Fermion Research](https://huggingface.co/FermionResearch/Neutrino-2) on x86-64 Linux. The GGUF uses the layout from [Daniel Oliveira’s Vulkan project](https://github.com/danslo/neutrino2-vulkan/tree/b2f73316b31148bb974b6c102c0ff1600ea58b9e). I added AVX2 code for CPU inference. The package has no GPU backend.

Powered by Neutrino, Fermion Research

## Which file?

| Download | Runtime | 2K F16 | 8K F16 | 128K F16 |
|---|---|---:|---:|---:|
| [Trellis · 5.23 GB](https://huggingface.co/paulccg/Neutrino-2-Trellis) | This custom build | 5,443 MiB | 5,639 MiB | 9,474 MiB |
| [Q5_0 · 18.65 GB](https://huggingface.co/paulccg/Neutrino-2-GGUF) | [Stock llama.cpp b13638](../) | 18,239 MiB | 18,430 MiB | 22,270 MiB |

These are CPU memory estimates from `llama-fit-params`. Leave additional space for the OS, tokenizer, runtime and other apps. Only the 2K F16 setting has chat results. The [GPU planner](https://paul-cch.github.io/which-gguf/neutrino-2/) is for Q5_0. On a supported Mac, I’d try Fermion’s original Mac file first.

## How fast was the packed model?

At four threads I measured **2.24 tokens/s with the AVX2 patch and 0.18 without it**. Both builds use Daniel Oliveira’s packed layout. On the same Linux VM, 31 decode steps took 13.83 seconds with the patch and 177.02 without it. Those are medians over four runs per build on one 52-token prompt. Model loading and the first prediction are separate.

[Inspect the four pairs](https://paul-cch.github.io/which-gguf/neutrino-cpu/#speed) · [Methods and score checks](../../../data/neutrino-2/packed/#how-fast-was-the-packed-model) · [Timing CSV](../../../data/neutrino-2/packed/timing/steps.csv)

## Start with the small package

Read the [Fermion Community License 1.1](../../../data/neutrino-2/LICENSE.md) and check your free space. You need Linux x86-64, AVX2, FMA, F16C, SSE4.2, glibc 2.34 or newer, libstdc++ and libgomp. I built the archive with GCC 11.4 on Ubuntu 22.04. Use a new directory. Inspect the [launcher](neutrino) and verify the archive before extraction. No weights are in the package.

```sh
set -e
base=https://github.com/paul-cch/which-gguf/releases/download/neutrino-cpu-v1.0.0
curl -fLSs "$base/neutrino-linux-avx2.tar.gz" -o neutrino-linux-avx2.tar.gz
echo 'e312ec58e9b497160d05183deb51bad8f2deb74790af8ab40c334791da787f8b  neutrino-linux-avx2.tar.gz' | sha256sum -c -
tar -xzf neutrino-linux-avx2.tar.gz
cd neutrino-linux-avx2
./neutrino --version
```

If that works, get the GGUF using the Hugging Face CLI. To reuse an existing copy, set `export MODEL=/path/to/Neutrino-2-Trellis.gguf` and skip the download line.

```sh
hf download paulccg/Neutrino-2-Trellis Neutrino-2-Trellis.gguf --revision v1.0 --local-dir .
./neutrino --verify
THREADS=2 CTX=2048 ./neutrino 'What is 17 + 25? Reply with just the number.'
```

I got `42`. For interactive chat, run `./neutrino`. The defaults are four threads, 2,048 positions, a reply limit of 128 and thinking off. The launcher checks its files at startup. `--verify` also checks the entire model. This build is for this exact GGUF. Only load a trusted file.

## Local API and chat checks

From the package folder, start `THREADS=2 CTX=2048 ./neutrino --server`. This starts an unauthenticated server on `127.0.0.1:8080`. Keep it local. From another terminal, try a single request.

```sh
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"What is 17 + 25? Reply with just the number."}],"temperature":0,"max_tokens":12}'
```

To repeat all eight checks, run `python3 -IB chat.py --test-local my-chat.json` from this source directory with the packaged server still running. Use a new file. The script compares the rendered prompts and token IDs with [Transformers](../references.json) before checking the responses, including streaming. Stop the server with Ctrl+C.

I asked seven short questions and repeated the addition question with streaming. The [packed model](../../../data/neutrino-2/packed/chat.json) returned seven expected answers. [Q5_0](../../../data/neutrino-2/direct.json) returned all eight. The packed model declined to repeat `K7Q9`, treating the string as copyrighted code. It reached the 12-token limit. Giving it 32 tokens confirmed the refusal. These checks cover chat behavior on this CPU. They don’t establish general answer quality, long-context performance or equivalence to Fermion’s runtime.

## Check the evidence offline

From this source directory with Python 3.12, run the following without any downloaded weights or third-party packages.

```sh
python3 -IB verify.py
python3 -IB compare.py ../../../data/neutrino-2/packed/timing check
python3 -IB timing.py
python3 -IB chat.py --check ../../../data/neutrino-2/packed/chat.json
python3 -IB viewer.py --offline neutrino-cpu.html
python3 -IB test_compare.py
python3 -IB test_reports.py
node --test ../../../tests/neutrino-cpu.test.js
```

The last command needs Node.js. `compare.py` checks all ten full and timed reports. `timing.py` matches them to all 256 timed rows in the CSV. `verify.py` checks the conversion manifest, answer hashes, [paired next-token scores](../../../data/neutrino-2/packed/paired.json) and synthetic timings. With `--gguf /path/to/Neutrino-2-Trellis.gguf` it also reads the header, all 1,051 tensors, padding and full file. `viewer.py` compares each model’s 63 CLI plans against the C API model and context byte counts. The saved HTML includes the data, fonts, code and notices.

## Build the runtime

Use a fresh destination on Linux, Bash, Git, Python 3.12, GCC and G++, binutils, CMake and Ninja. I used CMake 4.5.1 and Ninja 1.13.2. The runtime starts from [llama.cpp v1.1.1](https://github.com/ggml-org/llama.cpp/tree/1579b02545274244eb159d204218d8dfab37baf0). The script checks the base commit and [four upstream patches](upstream.json). It runs both synthetic tests before applying [the AVX2 changes](avx2.patch). A second build in the same environment produced an identical archive down to the last byte. Different tools and libraries may change the result.

```sh
JOBS=2 bash build.sh optimized
sha256sum optimized/neutrino-linux-avx2.tar.gz
JOBS=2 bash build.sh reference --reference
```

For an offline build, set `LLAMA_MIRROR` to a local clone with the v1.1.1 tag and `PATCH_DIR` to a directory with the four original files named in `upstream.json`. The reference build uses the same base, compiler flags and four upstream changes. It omits my additional patch. Both builds require an AVX2 machine. Use the reference build only for the comparison.

To repeat the memory measurements, set `MODEL` to the absolute path of the verified packed GGUF and run the following from the source directory.

```sh
bash memory.sh optimized "$MODEL" plans
diff -u ../../../data/neutrino-2/packed/cpu-fit.csv plans/cpu-fit.csv
diff -u ../../../data/neutrino-2/packed/cpu-one-output.csv plans/cpu-one-output.csv
```

The two planners use one sequence, two threads, flash attention, 512-token batches, 128-token microbatches and no repacking. The C API requests one output. The CLI planner can reserve more output space. Each CLI column rounds down separately to MiB. The two files have equal context allocations in all 63 matched settings.

## Can I try Vulkan?

The [Linux Vulkan kit](../vulkan/) uses the same 5.23 GB GGUF. Before downloading it, check your device against 392 synthetic operations and compare the RAM and VRAM split at several layer counts. The CPU package on this page runs without a Vulkan driver.

## What the AVX2 change does

[Trellis decoding](trellis.h) reuses a 256 KiB lookup table per codebook per thread. It checks the codebook contents and falls back to the original path if negation could overflow an 8-bit entry. A single use of an expert can combine decoding with its dot product. [Normal-float decoding](nf.h) unpacks 3, 4 or 5 bits per weight and accumulates integer dot products.

I checked 20,480 synthetic Trellis rows and 98,304 normal-float rows against the scalar decoders. In three timed repetitions per setting, the ratio of median scalar to AVX2 thread CPU time was [10.01–11.97× for Trellis](../../../data/neutrino-2/packed/trellis.csv) and [6.56–10.83× for normal-float](../../../data/neutrino-2/packed/nf.csv). These ratios apply only to the tested operations. They exclude loading, attention, routing and the rest of a full chat.

For two real prompts, I compared SHA-256 digests of the full 200,058-element float32 score vectors and the greedy token IDs. All three steps on the addition prompt and all 12 shared steps on the copy prompt matched. That covers 3,000,870 scores. The optimized copy run continued for another 20 steps with no reference comparison. The machine was paging, so I excluded throughput from these checks.

## Repeat the CPU comparison

Generate test inputs with the original tokenizer and template, Transformers 5.27.1, tokenizers 0.23.3 and Jinja2 3.1.6. Use fresh output paths. `MODEL` should point to the 5.23 GB file. All three input digests are pinned.

```sh
rev=8b242b071c7ff77d34a57c42deb4450d36ce7c27
hf download FermionResearch/Neutrino-2 tokenizer.json chat_template.jinja --revision "$rev" --local-dir original
mkdir prompts
python3 -IB inputs.py original short prompts/short.txt
python3 -IB inputs.py original full prompts/full.txt
python3 -IB inputs.py original time prompts/time.txt
ref="$PWD/reference/build/bin/profile"
fast="$PWD/optimized/build/bin/profile"
python3 -IB profile.py "$ref" "$MODEL" prompts/short.txt ref-add.json --mode short --threads 2
python3 -IB profile.py "$fast" "$MODEL" prompts/short.txt fast-add.json --mode short --threads 2
python3 -IB repeat_copy.py "$ref" "$MODEL" prompts/full.txt 12 ref-copy.json
python3 -IB repeat_copy.py "$fast" "$MODEL" prompts/full.txt 32 fast-copy.json
```

For a longer test, use a machine with enough free RAM to keep the weights resident. `compare.py` runs eight prompts with each build, then four timed pairs. Each build goes first twice. Each timed run starts with addition. It times the second prompt about the Moon, separates the initial prompt processing from subsequent token generation and excludes the first generated token from the decode rate.

```sh
python3 -IB compare.py results run --gguf "$MODEL" --prompts prompts --reference "$ref" --avx2 "$fast" --threads 4
python3 -IB compare.py results check
```

The reader requires equal prompt, score and token sequences across builds and repetitions. It checks every result file before reporting medians. A change in the CPU, compiler or thread count can affect the scores.

## Convert the original file

Follow the [pinned converter setup](https://github.com/paul-cch/which-gguf/tree/neutrino-fit-v1.0.0/tools/neutrino#rebuild-the-conversion) in `tools/neutrino` through the environment exports. That setup uses the b13638 GGUF Python writer, the local CPU functions from Fermion’s wheel and Daniel Oliveira’s decoder. The runtime uses a different, earlier llama.cpp revision. For this file, run only the following conversion steps from `tools/neutrino`.

```sh
python3 pack.py original "$decoder" trellis --plan
python3 pack.py original "$decoder" trellis --keep-free 5
python3 -IB packed/verify.py --gguf trellis/Neutrino-2-Trellis.gguf
```

The 4.80 GB server weights and 5.23 GB output need about 10.03 GB together, plus the environment and free-space reserve. Use a new output directory on a drive with hard links. The converter reads each expert, packs the tiles and checks that reversing the layout reproduces the original bits. It preserves the 6,144 packed expert matrices, packed attention and tiered output. The input embedding becomes Q8_0 and side tensors use GGML layouts. The model uses the repository tokenizer and template. It excludes the draft head, Fermion-KV and Fermion’s runtime.

## Attribution and use

Neutrino-2 by Fermion Research derives from [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) by Thinking Machines Lab. The [Fermion Community License 1.1](../../../data/neutrino-2/LICENSE.md) applies to the model, its derivatives and recipients. Review eligibility, commercial registration and restrictions on using the materials, outputs or activations to improve other language models. Preserve [NOTICE](../../../data/neutrino-2/NOTICE), [the original Apache 2.0 terms](../../../data/neutrino-2/LICENSE-APACHE-2.0.txt) and [the conversion notice](CHANGES.txt).

The package contains the [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/1579b02545274244eb159d204218d8dfab37baf0) and [Daniel Oliveira](../LICENSE) license texts, third-party notices and the [Which GGUF? code license](../../../LICENSE). The new code and checks are independent of Fermion Research. No Fermion SDK or serving software is included.
