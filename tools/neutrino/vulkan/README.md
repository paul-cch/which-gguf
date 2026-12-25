# Can my GPU run the 5.23 GB Neutrino-2 GGUF?

Powered by Neutrino, Fermion Research

**Check your Vulkan driver first.** This Linux kit tests the packed operations and estimates how much of [Neutrino-2 by Fermion Research](https://huggingface.co/FermionResearch/Neutrino-2) will land on your GPU. You can do both checks without the model. The same package runs the [Trellis GGUF](https://huggingface.co/paulccg/Neutrino-2-Trellis) if you decide to download it.

I tested Mesa’s software Vulkan driver on a CPU. I haven’t tested a physical GPU. [Daniel Oliveira](https://github.com/danslo/neutrino2-vulkan/tree/b2f73316b31148bb974b6c102c0ff1600ea58b9e) reports results for the original port on a Radeon 8060S. This build uses Vulkan. It needs no ROCm installation.

## Try it on Linux

You need x86-64, AVX2, FMA, F16C, SSE4.2, Python 3.10+ at `/usr/bin/python3` with LZMA, the system Vulkan loader and a Vulkan driver. I built the [22.65 MB archive](https://github.com/paul-cch/which-gguf/releases/tag/neutrino-vulkan-v1.0.0) on Ubuntu 22.04. It needs glibc 2.34 or newer, libgomp and a libstdc++ with `GLIBCXX_3.4.30`.

In a fresh directory, download the archive, check its digest, then run each test separately.

```sh
base=https://github.com/paul-cch/which-gguf/releases/download/neutrino-vulkan-v1.0.0
curl -fLO "$base/neutrino-linux-vulkan.tar.gz"
echo '70059da957ceb633c586ca4d1e711d7a52fd54182867c6e422da2f084fd711d5  neutrino-linux-vulkan.tar.gz' | sha256sum -c -
tar -xzf neutrino-linux-vulkan.tar.gz
cd neutrino-linux-vulkan
./neutrino --list-devices
./neutrino --check
./neutrino --fit -c 8K -ngl 0,32,40,48,all
```

1. **Look for your graphics card.** If the list shows `llvmpipe`, that entry uses your CPU. For a second card, add `--device Vulkan1` to the tests and the launch command.
2. **Look for all 392 comparisons to pass.** An unsupported operation may send work back to the CPU. A failed comparison means the CPU and Vulkan results disagreed. Stop and investigate a failure before trusting the output. A clean pass checks a set of small examples. It can’t guarantee a full model will run.
3. **Read the host row too.** Even `-ngl all` can leave most of the weights in RAM. Add the rows on a machine that shares memory. Leave room for the operating system, driver and runtime.

Save the estimates with `./neutrino --fit -c 8K -ngl 0,32,40,48,all --json > fit.json`. [Open the file in your browser](https://paul-cch.github.io/which-gguf/device/) or [download the viewer](https://github.com/paul-cch/which-gguf/releases/download/neutrino-vulkan-v1.0.0/llama-memory.html). The viewer works locally and can export a CSV.

## What happened on software Vulkan?

At 8K with F16 cache and all layers requested, the planner placed **114 MiB of weights on Vulkan0 and 4,862 MiB on the host**. Both use the same physical CPU here. The driver supports integer dot products in software. The port checks for acceleration before using its packed kernels.

| Test on Mesa lavapipe | Passed | Unsupported | Failed |
| --- | ---: | ---: | ---: |
| Downloadable build | 252 | 140 | 0 |
| Separate experiment using software integer dot products | 392 | 0 | 0 |

The underlying tester exited successfully even with 140 unsupported cases. `./neutrino --check` counts every case and returns 1 for that result. `--check --json` saves counts by operation. [Compare all cases](../../../data/neutrino-2/packed/vulkan-cases.csv) or [reproduce the software experiment](software.md).

I compared the sizing template with the full file on **63 CPU settings and 22 Vulkan settings** in the downloadable build. Every completed plan matched across weights, context, compute and total. At 128K, the driver rejected three more plans with device cache. Q4_0 worked there, as did F16 with `--no-kv-offload`. [See the accepted and rejected settings](../../../data/neutrino-2/packed/vulkan-plans.csv). These are buffer estimates.

The extracted package answered `42` for the arithmetic prompt below on software Vulkan at 2K. I also ran [eight short API checks](../../../data/neutrino-2/packed/vulkan-checks.json) with `--device none`. All eight matched the requested answers, including a streamed repeat. Seven matched the earlier CPU package. The difference was the copy prompt. This build returned `K7Q9` and stopped within the 12-token cap. The earlier package hit the cap. In a [CPU comparison](software.md#repeat-the-cpu-copy-check) on this same port, the original and optimized operators agreed on all 200,058 scores at each of the six steps. The earlier CPU package chose a different first token. One prompt can’t tell us which build is better.

## Load your model

Read the [Fermion Community License 1.1](../../../data/neutrino-2/LICENSE.md), including the eligibility, commercial registration and training restrictions. If you have the exact Trellis file already, set `MODEL` to its path. Otherwise use the Hugging Face CLI in the extracted directory.

```sh
hf download paulccg/Neutrino-2-Trellis Neutrino-2-Trellis.gguf --revision v1.0 --local-dir .
./neutrino --verify
./neutrino -c 8K 'What is 17 + 25? Reply with just the number.'
```

The launcher verifies the model digest before use. To keep all work on CPU, add `--device none`. If you have no Vulkan loader, use the [CPU-only package](../packed/). For stock llama.cpp use the [Q5_0 conversion](https://huggingface.co/paulccg/Neutrino-2-GGUF). The custom package has no weights, projector, speculative head or Fermion runtime.

[Chat, cache settings and the local API](USAGE.md) · [Test files](../../../data/neutrino-2/packed/) · [Changes](CHANGES.txt) · [Model notice](../../../data/neutrino-2/NOTICE) · [Apache terms](../../../data/neutrino-2/LICENSE-APACHE-2.0.txt) · [Port license](../LICENSE) · [Header notices](headers.txt)

## Build from source

From this directory in a checkout of [neutrino-vulkan-v1.0.0](https://github.com/paul-cch/which-gguf/tree/neutrino-vulkan-v1.0.0), use Bash, Git, Python, CMake, Ninja, GNU binutils, GCC and G++. Install the Vulkan development files and a `glslc` that supports `GL_EXT_integer_dot_product`. I used Python 3.12.13, CMake 4.5.1, Ninja 1.13.2, GCC 11.4 and the LunarG Vulkan SDK 1.4.313. Choose a new build directory.

```sh
python3 -IB test_run.py
JOBS=1 LOW_RAM=1 bash build.sh compiled
tar -xzf compiled/neutrino-linux-vulkan.tar.gz -C compiled
compiled/neutrino-linux-vulkan/neutrino --check
```

The build starts with [llama.cpp v1.1.1](https://github.com/ggml-org/llama.cpp/tree/1579b02545274244eb159d204218d8dfab37baf0). It applies Daniel Oliveira’s twelve patches in order, then the [AVX2 optimization](../packed/avx2.patch) and [test and lookup changes](backend.patch). The last upstream patch includes draft support in the source. I didn’t test speculative decoding. [Base patch hashes](../packed/upstream.json) and [remaining hashes](extra.json) pin the inputs. For an offline build, set `LLAMA_MIRROR` to a local clone with the v1.1.1 tag and `PATCH_DIR` to the directory holding all twelve original patches.

`LOW_RAM=1` splits the largest generated C++ array file into 13 compilation units, then links them into one object. I checked every length and all 16,263,624 shader bytes across its 583 arrays. Omit the option for a standard build.

## Recreate the sizing template

The release includes a 77,380-byte compressed GGUF header with dummy vocabulary strings. To recreate it, use the [b13638 Linux binaries and headers](https://github.com/ggml-org/llama.cpp/releases/tag/b13638). Set `BIN` to the directory containing that release’s `libggml-base.so`, `LLAMA_SRC` to its source checkout and `MODEL` to the verified GGUF.

```sh
c++ -O2 -std=c++17 ../../shape.cpp -I"$LLAMA_SRC/ggml/include" -L"$BIN" -lggml-base -o make-shape
LD_LIBRARY_PATH="$BIN" ./make-shape "$MODEL" sizing.bin
echo '6a616b7c3a958fa580ca735bb668611283486e5c917369ea488c96d92bbe25fc  sizing.bin' | sha256sum -c -
python3 -IB -c 'from pathlib import Path as P; import lzma; P("sizing.xz").write_bytes(lzma.compress(P("sizing.bin").read_bytes(), preset=4))'
cmp sizing.xz ../../../data/neutrino-2/packed/trellis-shape.xz
```

b13638 writes four dimensions per tensor, padding with ones. The v1.1.1 writer can omit trailing ones. I checked all 1,051 tensor names, shapes, storage types and offsets in both headers. The original weights, chat template, merges and token strings are absent. The planner uses a temporary sparse file and removes it when done.
