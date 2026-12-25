# Run Loyal Puli 1.5 on a Linux CPU

Powered by Loyal Puli 1.5 by [Loyal](https://loyal.ai). Which GGUF? reads the original packed weights and quantizes activations on an x86-64 CPU with AVX2 and FMA. This independent text runner needs neither CUDA nor PyTorch.

## Start with the 6.98 GB Puli 1.5 download

**If you see `SHA256SUMS differs` with 1.5**, use the 0.3.1 wheel below and point `--model-dir` at your existing download. The [Mac update](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/tree/0a1513241ed08e53fcc3e6695f7bb0b69249c4a4) added `puli_mlx.py` and changed the README. We checked all 55 weight files against both lists. They match. The CPU runner accepts both snapshots and keeps the same download directory.

Read the [license](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/blob/a3a0fa4d2e87904e685058327d790f532a07efcf/LICENSE-NAL.txt) and [usage policy](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/blob/a3a0fa4d2e87904e685058327d790f532a07efcf/USAGE_POLICY.md) first. The model is intended for adults. Section 10 requires attribution, including on private runs. Section 11 restricts integration with Anthropic products and use of the weights and outputs. The independent runner is MIT licensed.

Use the [Linux wheel](https://github.com/paul-cch/which-gguf/releases/tag/puli-cpu-v0.3.1) with [uv](https://docs.astral.sh/uv/), glibc 2.34 or later and the GNU OpenMP runtime. Allow 9 GiB of free disk space for the model and environment. The first command downloads the program and the selected checkpoint. Leave off `--download` on later runs.

```sh
wheel=https://github.com/paul-cch/which-gguf/releases/download/puli-cpu-v0.3.1/which_gguf_puli_cpu-0.3.1-cp312-cp312-linux_x86_64.whl
uvx --python 3.12 --from "$wheel" puli-cpu --release 1.5 --download --compact -i
```

Already have [Loyal’s download](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B)? Use the same wheel variable and point the runner at the existing directory. It verifies all 55 weight files, the tokenizer, template, configuration, policy and licenses. No model repository Python runs.

```sh
uvx --python 3.12 --from "$wheel" puli-cpu --release 1.5 --model-dir ./Puli1.5 --check
uvx --python 3.12 --from "$wheel" puli-cpu --release 1.5 --model-dir ./Puli1.5 --compact 'What is 17 + 25? Just the number.'
```

1. **Use `--compact` for limited RAM.** The runner maps the 6.95 GB of packed weight files read-only. Each worker expands one ternary row at a time. This avoids a second checkpoint on disk. A machine that cannot keep the active weights in RAM will read them from disk repeatedly and can be very slow.
2. **Leave off `--compact` for repeated use with more RAM.** The runner unpacks the same codes once into an AVX2 layout in memory. Both paths use the same tokenizer and arithmetic. Use `--precise` to reduce activation rounding error.
3. **Select the version for downloads and cached runs.** Use `--release 1.5` for Puli 1.5. The default is 1.0. With an existing `--model-dir`, the runner can identify either release from its checksum list. An explicit choice must match. Each release has its own pinned files and cache. The older `--mapped` download only works with Puli 1.0.

Puli 1.5 uses `reasoning_effort` in its chat template. The runner requests low effort and opens the answer channel directly. Use `--think low` to allow a separate reasoning step. Thinking counts toward `--max-tokens`. In [one short copying test](../tools/puli/#short-retrieval-test) the default returned all three codes in nine tokens. With `--think low` the model used all 96 allowed tokens and returned none. Interactive mode caches only the fixed prompt prefix. Each input starts a new conversation. The limit is 8,192 tokens including the template and reply.

[Rebuild the GGUF](../tools/puli/) · [Star Which GGUF?](https://github.com/paul-cch/which-gguf) to find the runner, test scripts and hardware guides again.

## Original Puli 30B (1.0)

Powered by Loyal Puli 30B by [Loyal](https://loyal.ai) when using the original weights. The optional AVX2 files are based on Loyal Puli 30B by [Loyal](https://loyal.ai). Which GGUF? repacked their ternary weights for memory mapping and uses quantized activations.

Use the original 7 GB download on an x86-64 Linux machine with AVX2 and FMA. The runner works without a GPU, PyTorch or a separate 56 GB checkpoint. Start with a short question. A 30B model takes time on a CPU.

**Before you run it**, read [Loyal’s license](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/4050012f91e3fb088446b4938b4fbb3553564bc0/LICENSE-NAL.txt) and the [usage policy](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/4050012f91e3fb088446b4938b4fbb3553564bc0/USAGE_POLICY.md). The model is intended for adults. Section 10 requires attribution, including on private runs. Section 11 restricts integration with Anthropic products and use of the weights and outputs. The independent runner is MIT licensed. No endorsement by Loyal or Meta is implied.

**[Run a local Chat Completions server](../tools/puli/server/)** with the original files, this runner’s cache or the mapped layout. The [command builder](https://paul-cch.github.io/which-gguf/loyal-puli-30b/#layout=original&run=api&files=folder) can reuse an existing download.

### Try Puli 1.0

**Already have the model?** The runner accepts [Loyal’s corrected list](https://huggingface.co/LoyalAI/Loyal-Puli-30B/tree/c3f0671a235f6a97c7be62a547ed7cb2117b607a), the [earlier list](https://huggingface.co/LoyalAI/Loyal-Puli-30B/tree/4050012f91e3fb088446b4938b4fbb3553564bc0) and the [separate CUDA repair folder](../tools/puli/cuda/). The three lists differ only in the README entry. All 55 weight files still have to match. The CPU runner checks the files it uses and can reuse its previous cache. It never needs a README repair.

```sh
puli-cpu --model-dir ./Puli --check
puli-cpu --model-dir ./Puli --compact -i
```

Add `--compact` for either generation of the original packed files. It maps the existing download directly and trades CPU work for a smaller weight layout. The separate `--mapped` format already contains prepacked AVX2 data and cannot be combined with `--compact`.

[Open the CPU notebook in Colab](https://colab.research.google.com/github/paul-cch/which-gguf/blob/puli-cpu-v0.3.1/puli-cpu/quickstart.ipynb) · [Read the notebook](quickstart.ipynb) · [Linux wheels for Python 3.11–3.14](https://github.com/paul-cch/which-gguf/releases/tag/puli-cpu-v0.3.1)

With [uv](https://docs.astral.sh/uv/), use the CPython 3.12 wheel on x86-64 Linux with glibc 2.34 or later and the GNU OpenMP runtime. The first run downloads the program, its Python dependencies and the model. Subsequent runs can omit `--download`.

```sh
wheel=https://github.com/paul-cch/which-gguf/releases/download/puli-cpu-v0.3.1/which_gguf_puli_cpu-0.3.1-cp312-cp312-linux_x86_64.whl
uvx --python 3.12 --from "$wheel" puli-cpu --download -i
```

Ask one question per line, for example `What is the capital of Japan? One word.` Each question starts fresh. The runner keeps the weights and the fixed template prefix in memory. Previous questions and answers do not enter the next prompt. Type `/quit` or press Ctrl-D to stop.

For a regular Python environment, install the same wheel with `python3.12 -m pip install "$wheel"`. If you already have the [original files](https://huggingface.co/LoyalAI/Loyal-Puli-30B/tree/4050012f91e3fb088446b4938b4fbb3553564bc0), skip the download and point to the folder containing `SHA256SUMS`, `LICENSE-NAL.txt` and the layer files.

```sh
puli-cpu --model-dir ./Puli --check
puli-cpu --model-dir ./Puli 'Give the French word for snow.'
```

### Choose a Puli 1.0 layout

| Files | Download | What happens when you start the program |
|---|---:|---|
| [Original packed files](https://huggingface.co/LoyalAI/Loyal-Puli-30B) | 7.00 GB | The CPU unpacks groups of five trits into an interleaved two-bit layout in RAM. |
| [AVX2 SafeTensors](https://huggingface.co/paulccg/Loyal-Puli-30B-AVX2) | 8.51 GB | The program maps the prepared arrays read-only, skipping the initial repack. Use `--mapped` on every invocation. |

Both paths use the same CPU kernels and the same learned coefficients. The mapped files are specific to this runner. Download size is different from the memory needed to run the model. Repacking or mapping the weights, tokenizer, cache and working buffers all affect peak memory. A machine with very little free memory may repeatedly fetch pages from disk. Leave room for the operating system.

In an [eight-prompt check](../data/puli-cpu.json) on a four-thread Linux CPU, the original and mapped files produced identical token IDs. Peak resident memory was 7.90 GiB with the original layout and 7.73 GiB with the mapped layout. Each matched seven answers and missed the copying instruction. For a first run, leave at least 10 GiB of available RAM and 11 GiB of free disk. Long requests can need more.

![Puli CPU mapped download, measured memory and token agreement across eight prompts](../media/puli-cpu.png)

```sh
# Download and verify only the prepared layout.
puli-cpu --mapped --download --check
puli-cpu --mapped --threads 4 -i

# Build the mapped files locally instead, using an existing complete snapshot.
python3 -m puli_cpu.repack ./Puli ./Puli-AVX2
puli-cpu --mapped --model-dir ./Puli-AVX2 --check
```

New local repacks correct the base model name in NOTICE. The runner verifies both the original and corrected manifests. All tensor hashes are identical. The converter checks the input files, writes to a new directory and checks every output tensor. Allow 9 GiB of extra disk space. The runner checks the SHA-256 manifest and each selected file at startup. This adds I/O even when you choose memory mapping. By default, downloads go to separate folders under `~/.cache/which-gguf/puli`. The runner honors `XDG_CACHE_HOME`.

## Generation controls

| Option | Effect |
|---|---|
| `--threads 4` | Select OpenMP worker count. The default uses up to four CPU cores. |
| `--max-tokens 64` | Limit the reply, including any thinking. The default is 128 tokens. |
| `--precise` | Run an extra projection pass on the activation rounding residual. This takes longer. |
| `--think low` | Allow reasoning before the final answer. Also accepts `medium`, `high` and `xhigh`. Increase the token budget if necessary. |
| `--temperature 1 --seed 44` | Sample from the top 64 with top-p 0.95. The default is greedy. |
| `-` | Read a single plain-text prompt from stdin. |
| `--quiet` | Hide progress and timing. The required model credit still goes to stderr. |

By default, the runner renders Loyal’s template with low reasoning strength and prefills the user-facing answer marker. This skips the separate thinking channel. When you select `--think`, the runner waits for that marker and displays only the answer. It never executes a tool. The CLI supports one text prompt at a time and 8,192 total tokens, including the template and reply. It does not expose a server. Generated answers can be incomplete, repetitive or incorrect.

## Install from source

Use a virtual environment with Python 3.11 or later, the matching development headers and a C++17 compiler with AVX2, FMA and OpenMP support. From this repository’s root on Linux, run the following.

```sh
python3 -m venv .puli-venv
. .puli-venv/bin/activate
python3 -m pip install ./puli-cpu
python3 -m unittest discover -s puli-cpu/tests
puli-cpu --download --check
```

The runner fetches a pinned list of model data files only when explicitly asked. It verifies the template before rendering it and never imports model repository code. To use it offline, install the dependencies and provide a local model directory.

## How it works

The CPU kernel applies the learned diagonal and a normalized 512-point Walsh–Hadamard transform to each input. For the repacked layout a 32-byte load provides 128 ternary coefficients. Compact mode decodes five trits per byte and handles rows that share a byte. AVX2 sign and integer dot-product instructions apply their per-group gains before a floating-point block reduction. The embedding uses three-bit codes. Four-bit and int8 paths handle the other matrices.

For each projection, the runner uses a signed eight-bit approximation to the transformed activations. Two-pass mode quantizes and evaluates the residual as well. This differs numerically from Loyal’s CUDA and Metal implementations. Attention uses float32 with a sliding cache on 39 layers and full attention on 13.

[Kernel tests](tests/) · [Short-answer protocol](../tools/puli/probes.md) · [GGUF conversion](../tools/puli/) · [Which GGUF? memory calculator](https://huggingface.co/spaces/paulccg/which-gguf)
