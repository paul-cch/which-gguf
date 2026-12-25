# Neutrino-2 on a Linux CPU

Powered by Neutrino, Fermion Research

This archive runs the **5.23 GB [Trellis GGUF](https://huggingface.co/paulccg/Neutrino-2-Trellis)**. The file needs a custom llama.cpp build. If you already have the [18.65 GB Q5_0 version](https://huggingface.co/paulccg/Neutrino-2-GGUF), use stock b13638 and [these commands](https://github.com/paul-cch/which-gguf/tree/neutrino-fit-v1.0.0/tools/neutrino). The formats differ.

## What you need

1. An x86-64 Linux system with AVX2, FMA, F16C and SSE4.2. The release binaries also need glibc, libstdc++ and libgomp. They were built with GCC 11.4 on Ubuntu 22.04. Use a current Linux distribution and check the archive checksum before extracting it into a fresh directory.
2. Free space for `Neutrino-2-Trellis.gguf` (5,230,688,960 bytes), the archive and extracted programs. Allow extra RAM for the context and the rest of the system. The model uses memory mapping and can slow down if the OS needs to fetch weights from disk frequently.
3. Read the [Fermion Community License 1.1](licenses/model/LICENSE.md). It governs Neutrino-2 and its derivatives, including the GGUF. Check eligibility, registration requirements for commercial use and restrictions on using the materials, outputs and activations.

## Run

From the extracted `neutrino-linux-avx2` folder, check that the program starts. Download the file only if you need it.

```sh
./neutrino --version
hf download paulccg/Neutrino-2-Trellis Neutrino-2-Trellis.gguf --local-dir .
./neutrino --verify
./neutrino 'What is 17 + 25? Reply with just the number.'
```

Set `MODEL` to use an existing local file. `--verify` checks the entire model. Normal startup checks the file size, header and bundle checksums. The launcher never downloads weights. The one-shot command supports output redirection with `--simple-io`. Use trusted files only.

```sh
export MODEL=/path/to/Neutrino-2-Trellis.gguf
THREADS=4 CTX=2048 LIMIT=256 ./neutrino
```

For the local API, use `./neutrino --server` on a trusted machine. This listens on `127.0.0.1:8080` without authentication. Keep the port local. To stop the server press Ctrl+C in its terminal. Here’s a request from a second terminal.

```sh
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"What is 17 + 25? Reply with just the number."}],"temperature":0,"max_tokens":12}'
```

The launcher uses thinking off, an explicit template setting, a 2,048-token context and four threads by default. It includes no GPU backend, speculative head or Fermion-KV. The `bin/profile` binary is for the [comparison script](https://github.com/paul-cch/which-gguf/tree/neutrino-cpu-v1.0.0/tools/neutrino/packed).

## Source and notices

The base is [llama.cpp v1.1.1](https://github.com/ggml-org/llama.cpp/tree/1579b02545274244eb159d204218d8dfab37baf0). The first four [patches by Daniel Oliveira](https://github.com/danslo/neutrino2-vulkan/tree/b2f73316b31148bb974b6c102c0ff1600ea58b9e) implement this layout. Which GGUF? adds the AVX2 decoder, normal-float arithmetic, launcher and comparison driver. This is an independent build.

See [the changes to Fermion’s model](CHANGES.txt), [model attribution](licenses/model/NOTICE), [the original Apache 2.0 terms](licenses/model/LICENSE-APACHE-2.0.txt) and the other acknowledgements in `licenses/`. Source revisions and upstream patch digests are in `upstream.json`.
