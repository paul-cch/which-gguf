# Chat with Nemotron Dory 2.0 on a Linux CPU

These programs come from [the llama.cpp fork and revision in NVIDIA’s guide](https://github.com/shan18/llama.cpp/tree/c7a2009584dce855eb7dece379010e89f1ceb521). This independent build includes the CLI, API server and memory checker. Download the GGUF separately and review its model card and license first.

<!-- target -->
The [v1.0 binaries](https://github.com/paul-cch/which-gguf/releases/tag/dory-v1.0) require Linux x86-64 with SSE4.2, AVX, AVX2, BMI2, F16C and FMA. Check that the host provides glibc 2.34, GLIBCXX 3.4.30, CXXABI 1.3.13, GOMP 4.5 and OMP 1.0 or compatible newer versions. The README in each archive lists its linked system libraries.
<!-- /target -->

## Try a local file

Run these commands from the directory where you extracted the archive. Use a fresh directory to keep the files separate from any source checkout.

```bash
(cd llama.cpp-dory && sha256sum --check SHA256SUMS)
./llama.cpp-dory/chat.sh ./weights/your-file.gguf
```

Replace the example path with a Dory 2.0 file. Pass a quoted prompt after the filename for a single reply. The script runs offline with two CPU threads, 4,096 tokens, F16 cache and reasoning off. It explicitly selects two loops with a separate cache for each. NVIDIA suggests starting at two loops. For sensitive prompts, start an interactive chat and type them there to avoid putting them in your shell history.

## Change context, loops or cache format

Choose a file and settings in the [Dory calculator](https://paul-cch.github.io/which-gguf/nemotron-dory-2/). Skip its source build. The included binaries have the same paths. Use the download step for a pinned, checksum-verified file. The server command binds to 127.0.0.1 and exposes a local HTTP API with no login. Leave it on loopback. Stop the process with Ctrl+C.

The calculator plans one server slot. The CLI has its own defaults. The buffer totals exclude process overhead and other applications. Always leave spare RAM.

## Build it yourself

Use Git, CMake, Ninja, a C++17 toolchain and OpenMP. Run from the extracted directory’s parent.

```bash
git clone --filter=blob:none --no-checkout https://github.com/shan18/llama.cpp.git dory-source &&
git -C dory-source checkout --detach c7a2009584dce855eb7dece379010e89f1ceb521 &&
bash llama.cpp-dory/linux.sh dory-source dory-build
```

The build script targets the same x86-64 CPU features as this archive. For a different CPU, use the native build instructions in the calculator. See LICENSE and NOTICES.txt for upstream licenses. The scripts use the MIT license in LICENSE-Which-GGUF.
