# Check Vulkan before you download Neutrino-2

Powered by Neutrino, Fermion Research

This independent Linux package runs the [5.23 GB Trellis GGUF](https://huggingface.co/paulccg/Neutrino-2-Trellis) with a custom build of llama.cpp. **Try the first three commands without the model.** You need Linux on x86-64, an AVX2 CPU with FMA, F16C and SSE4.2, Python 3.10 or later with LZMA, glibc, libstdc++, libgomp, the system Vulkan loader and your GPU’s Vulkan driver.

I tested with Mesa’s software Vulkan driver on a CPU. I haven’t tested a physical GPU. [Daniel Oliveira’s port](https://github.com/danslo/neutrino2-vulkan/tree/b2f73316b31148bb974b6c102c0ff1600ea58b9e) reports results on a Radeon 8060S.

## Check the driver

From the extracted `neutrino-linux-vulkan` folder, run each command separately.

```sh
./neutrino --list-devices
./neutrino --check
./neutrino --fit -c 8K
```

1. **Find your GPU.** The default is `Vulkan0`. If the driver lists another device, add its name to each command, for example `--device Vulkan1`. A listing for `llvmpipe` means software rendering.
2. **Check the operations.** A complete pass means all 392 synthetic comparisons with the CPU passed. Packed experts need accelerated integer dot products. With unsupported operations, llama.cpp may keep much of the model on the CPU. If any comparison fails, stop and check the driver. `--check` returns 0 for a complete pass, 1 for an incomplete or failed comparison and 2 when it can’t run or read the tests.
3. **Check the memory.** Read the weights, context, compute and total columns for each device and for the host. A request for all layers can still leave weights in RAM. For shared memory, add the rows together. Leave headroom for the OS, other apps, the driver and runtime overhead. The plan estimates buffers. It cannot tell you speed or peak memory.

## Compare different settings

```sh
./neutrino --fit -c 32K -ngl 0,32,40,48,all
./neutrino --fit -c 32K --kv q8_0/q4_0
./neutrino --fit -c 128K --no-kv-offload
./neutrino --fit -c 32K -ngl 0,32,40,48,all --json > fit.json
```

Open `fit.json` in the [local memory viewer](https://paul-cch.github.io/which-gguf/device/). The file stays in your browser. The report omits model paths, device descriptions, available memory and prompts. `./neutrino --check --json` gives a separate summary of the comparisons.

Use `-c` for context length including the reply. The default is 8,192. Use a multiple of 256 from 512 to 131,072. For one cache type, choose `f16` (default), `q8_0` or `q4_0`. Use a slash for different key and value types, keys first. Lower precision can change answers.

Use `-ngl` for offload. This model repeats layers. Several adjacent settings can have the same weight allocation. The output layer counts too, so include `all` in a comparison. Zero layers can still use the device for compute. For CPU only, use `--device none`. If a long context fails, try a shorter one or `--no-kv-offload` to keep the cache in system RAM. Reuse the settings you tested for chat or the server.

The planner uses a small sizing template. It needs a temporary filesystem that supports sparse files. It writes about 3 MB, gives the file a logical size of about 5.22 GB and removes it after the check.

## Run the model

Read the [Fermion Community License 1.1](licenses/model/LICENSE.md) before downloading the model. Check eligibility, registration for commercial use and the restrictions on training with outputs or activations.

Use an existing local file by setting `MODEL` to its path. Otherwise download it once with the Hugging Face CLI.

```sh
hf download paulccg/Neutrino-2-Trellis Neutrino-2-Trellis.gguf --revision v1.0 --local-dir .
./neutrino --verify
./neutrino 'What is 17 + 25? Reply with just the number.'
```

The launcher verifies the archive contents and the full 5,230,688,960-byte model before chat or serving. This can take time on a slow disk. It asks the planner for the requested Vulkan settings before loading. The launcher runs offline. It includes no model weights, projector, speculative head or Fermion runtime.

For interactive chat, omit the question. Use one layer setting, for example `./neutrino -c 32K -ngl 40 --threads 4 --limit 256`. The defaults are two CPU threads, 128 generated tokens for chat and thinking off. A single question uses greedy decoding.

## Local API

On a trusted machine, run `./neutrino --server`. The API listens on `127.0.0.1:8080` without authentication. Keep the port local. Set `max_tokens` in the request from a second terminal.

```sh
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"What is 17 + 25? Reply with just the number."}],"temperature":0,"max_tokens":12}'
```

Press Ctrl+C in the server terminal to stop it.

[Source and test notes](https://github.com/paul-cch/which-gguf/tree/neutrino-vulkan-v1.0.0/tools/neutrino/vulkan) · [Changes](CHANGES.txt) · [Model notice](licenses/model/NOTICE) · [Original Apache terms](licenses/model/LICENSE-APACHE-2.0.txt) · [Vulkan notices](licenses/vulkan-headers.txt)
