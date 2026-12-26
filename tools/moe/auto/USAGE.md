# Preview the llama.cpp expert cache

Check **one GPU** with the automatic fitter used by `llama-server` in b13638. The kit contains a small Linux executable, Python code, licenses and compressed sizing templates. It needs no network and ships no model weights or GPU drivers.

## Before you start

Use a fresh directory, a trusted copy of the [kit](https://github.com/paul-cch/which-gguf/releases/tag/moe-auto-v1.0.0) and the official [b13638 Linux x64 build](https://github.com/ggml-org/llama.cpp/releases/tag/b13638). Check the [archive hashes](https://github.com/paul-cch/which-gguf/tree/moe-auto-v1.0.0/tools/moe/auto#install). Use the Vulkan, CUDA 12.8 or CUDA 13.5 archive with a compatible driver and runtime. You need Python 3.10+ with LZMA and a temporary filesystem that supports sparse files.

I tested Mesa lavapipe software Vulkan on x86-64 Linux. I haven’t tested a physical GPU or executed CUDA kernels. The program checks the release libraries against `libraries.json` and stops if the backend or build differs. Use a trusted system, runtime directory and driver.

Extract the two archives side by side. From the `expert-cache` folder, verify the files, find the device name and list the available models.

```sh
sha256sum --check SHA256SUMS
../llama-b13638/llama-server --list-devices
python3 -IB auto.py --list
```

## Try Inkling

Choose a device from the list. Use `CUDA0` instead of `Vulkan0` for the first NVIDIA card in a CUDA build. If the driver says `llvmpipe`, it is running on your CPU.

```sh
python3 -IB auto.py unsloth/Inkling-2-Mini-GGUF:UD-IQ4_XS \
  --bin ../llama-b13638 --device Vulkan0 --cpu-moe \
  -c 8K,32K,64K --kv q8_0 --reserve 1024
```

For a file you can open in the [reader](https://paul-cch.github.io/which-gguf/moe/auto/), append `--json > fit.json` to the command. Choose a new output name each time. The report includes the public build ID and revision, the settings, individual buffers in bytes, total and free device memory in MiB, and flags for integrated or software devices. It omits paths, device descriptions, tokens and prompts.

## How to read the result

- **Before** uses the starting placement. `--cpu-moe` keeps the experts on CPU even when the initial device plan fits. Without that option the fitter may leave the original placement alone. Check both memory pools.
- **After** uses the fitter’s selected settings. The device total already includes any expert cache. The microbatch, batch, placement and loading mode can also change. Keys and values use F16 by default. For mixed precision put keys first, as in `--kv q8_0/q4_0`.
- **Reserve** is `--fit-target` in MiB. The default here is 1,024. The fitter uses available memory at that instant. It does not test throughput or guarantee peak RAM or VRAM. Shared memory may need to hold both totals.
- **Microbatch** normally starts at 512. The fitter can try larger values. The kit fixes it at 512 for NemoChonk on Vulkan because a larger trial failed on Mesa’s software driver. Use `--ubatch 128`, `256` or `512` to hold it fixed.
- **Server settings** assume one slot, Flash Attention, `-ngl all`, `--no-repack`, two CPU threads by default and `--fit off`. The last option turns off a separate fitting pass. Use `--threads` to change both thread counts. There is no separate draft model, vision projector or MTP context in these estimates.

For an actual run, use your real GGUF, any required companion files and the same settings. The server chooses a cache again. Copying the whole MiB value from “same as” can change the plan because the fitter uses bytes. Check the startup log and leave room for the rest of the system.

[Source, software checks and limits](https://github.com/paul-cch/which-gguf/tree/moe-auto-v1.0.0/tools/moe/auto) · [Run the viewer offline](https://github.com/paul-cch/which-gguf/releases/download/moe-auto-v1.0.0/expert-cache.html)
