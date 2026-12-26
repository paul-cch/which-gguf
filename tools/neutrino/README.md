# Neutrino-2 for stock llama.cpp

[Check memory](https://paul-cch.github.io/which-gguf/neutrino-2/) · [GGUF](https://huggingface.co/paulccg/Neutrino-2-GGUF) · [Offline tools](https://github.com/paul-cch/which-gguf/releases/tag/neutrino-fit-v1.0.0) · [Measurements](../../data/neutrino-2/)

[Neutrino-2](https://huggingface.co/FermionResearch/Neutrino-2) is a looped mixture of experts by Fermion Research. This independent conversion uses [Daniel Oliveira’s decoder](https://github.com/danslo/neutrino2-vulkan/tree/b2f73316b31148bb974b6c102c0ff1600ea58b9e) and ordinary GGML tensor types. The download is **18.65 GB**. It runs on a Linux CPU with [llama.cpp b13638](https://github.com/ggml-org/llama.cpp/releases/tag/b13638). I haven’t tested CUDA or long-context quality.

Powered by Neutrino, Fermion Research

For Linux x86-64 with AVX2, the [5.23 GB Trellis file](https://huggingface.co/paulccg/Neutrino-2-Trellis) and [custom CPU runtime](packed/) offer a smaller option. [Compare both files at the same context length](https://paul-cch.github.io/which-gguf/neutrino-cpu/) before downloading.

## Check your machine first

Use [neutrino-fit.pyz](https://github.com/paul-cch/which-gguf/releases/download/neutrino-fit-v1.0.0/neutrino-fit.pyz) with Python 3.10+ and a trusted `llama-fit-params` on your path. Check its [SHA-256](https://github.com/paul-cch/which-gguf/releases/download/neutrino-fit-v1.0.0/SHA256SUMS). The 125 KB archive carries tensor dimensions and types, numbered token placeholders and the original notices. It needs no weights or Python packages.

```sh
llama-fit-params --list-devices
python3 -I neutrino-fit.pyz --device CUDA0
python3 -I neutrino-fit.pyz --device CUDA0 --n-cpu-moe 0..24 --json > fit.json
```

Substitute a device from the first command. Open the JSON in the [viewer](https://paul-cch.github.io/which-gguf/neutrino-2/#local) or its [standalone copy](https://github.com/paul-cch/which-gguf/releases/download/neutrino-fit-v1.0.0/neutrino-2.html). Use a new filename. Check the RAM and VRAM budgets separately on a discrete GPU. On a Mac, add the host, repack and Metal rows together. Keep space for the OS, other apps, the vocabulary and the runtime.

| What to check | Extra arguments |
|---|---|
| CPU only | `--device none --gpu-layers 0` |
| Layer placement at 8K | `--gpu-layers 0,24,25,26,32,40,48,all` |
| 32K with Q8 keys and Q4 values | `--context 32k --kv q8_0/q4_0` |
| First N blocks of experts on the CPU | `--n-cpu-moe 0,6,12,18,24` |
| Expert cache, if supported | `--moe-cache-mib 0,2048,4096` |
| Keep KV on the CPU | `--no-kv-offload` |
| Pick a specific local build | `--binary /path/to/llama-fit-params` |

Use one placement option at a time. Both expert sweeps request `-ngl all --no-repack`. The cache sweep also passes `--cpu-moe`. The archive uses a local sparse file and the planner’s offline mode. It checks sparse support before setting the apparent file size to 18.64 GB. On the filesystems tested, the stripped header took about 3 MB. A successful plan can still fail during loading or inference.

The [M3 example](https://paul-cch.github.io/which-gguf/neutrino-2/#set=mac&i=3&ram=13) explains a surprise. On b13368, `-ngl 24` and `-ngl 25` both placed 467 MiB of weights on Metal. At 26 that grew to 1,164 MiB. The model stores 24 distinct blocks, repeats the middle 12 three times and uses [48 cache slots](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/src/models/inkling2-loop.cpp#L24-L37). The b13638 [placement rule](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/src/llama-model.cpp#L1971-L1996) starts at `max(49 - N, 0)`. At 26 it reaches the last physical block, number 23.

On a supported 16 GB Mac, try Fermion Research’s [4.84 GB Mac file](https://huggingface.co/FermionResearch/Neutrino-2#files) first. Its compressed format, speculative head and Fermion-KV have different memory and speed characteristics. The 5.2 GB GGUF in Daniel’s project needs his patched Vulkan build.

## Run on a Linux CPU

Use Bash from this directory. Download only after checking the [Fermion Community License 1.1](../../data/neutrino-2/LICENSE.md) and your free disk space. The helper uses a local file, two threads, 2,048 tokens of context and thinking off. A tight memory limit can cause heavy disk reads. The memory planner is a better guide to a comfortable working set than the RSS on a machine that pages heavily.

```sh
hf download paulccg/Neutrino-2-GGUF Neutrino-2-Q5_0.gguf --local-dir .
bash run.sh --verify
bash run.sh 'What is 17 + 25? Reply with just the number.'
```

For an interactive session, omit the question. Set `MODEL` if the GGUF is elsewhere. The one-shot command uses `--simple-io` so you can redirect the answer to a file. `bash run.sh --server` serves a local API on `127.0.0.1:8080`. Keep it on a trusted machine. The checks below use a private Unix socket.

## Repeated calls

If your agent repeats the same tool call, [check the saved session](https://paul-cch.github.io/which-gguf/tool-calls/loops/) or [pause the next repeat in Pi](https://paul-cch.github.io/which-gguf/tool-calls/loops/#guard). On b13638 this GGUF’s template [kept all three earlier reasoning labels](https://paul-cch.github.io/which-gguf/tool-calls/loops/#template=neutrino) even with `--no-reasoning-preserve`. This checks prompt formatting only.

## Empty replies

On b13638, turning thinking off can produce a blank reply even when the model generated text. Use **both** of these flags.

```sh
--reasoning off --chat-template-kwargs '{"add_generation_prompt":false}'
```

The [template’s last condition](https://huggingface.co/FermionResearch/Neutrino-2/blob/8b242b071c7ff77d34a57c42deb4450d36ce7c27/chat_template.jinja#L183) adds the assistant header when `add_generation_prompt` is true **or undefined**. [llama.cpp renders twice](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/common/chat.cpp#L1379-L1399) to find what the assistant prompt contributes. Normally it [only sets the key when true](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/common/chat.cpp#L1316-L1328). Both renders therefore include the header and the response parser sees an empty prefix.

Supplying the missing default lets the parser recover the 33 bytes `<|message_model|><|content_text|>`. The real generation pass still sets the key to true. For a single chat API request on a server with thinking off, the setting belongs **inside** `chat_template_kwargs`. Setting the top-level request key to false would change the actual prompt.

Run the parser test without model weights on Linux x86-64. The release archive is [llama-b13638-bin-ubuntu-x64.tar.gz](https://github.com/ggml-org/llama.cpp/releases/download/b13638/llama-b13638-bin-ubuntu-x64.tar.gz). Set `BIN` to its extracted library directory. The script checks the Linux library hashes.

```sh
git clone --branch b13638 --depth 1 https://github.com/ggml-org/llama.cpp.git llama.cpp
rev=8b242b071c7ff77d34a57c42deb4450d36ce7c27
hf download FermionResearch/Neutrino-2 chat_template.jinja --revision "$rev" --local-dir original
echo 'e0246c3b9a0cc37fc74a1f00fbd80179010692700c8bb5c514bc8f9466b00c23  original/chat_template.jinja' | sha256sum -c -
bash build-parser.sh llama.cpp "$BIN" parser
LD_LIBRARY_PATH="$BIN" ./parser original/chat_template.jinja
```

The synthetic reply is `42` followed by the end-of-message token. [All four checks](../../data/neutrino-2/parser.txt) preserve the prompt bytes. The thinking-off cases change from blank to `42`, both whole and streamed. With thinking on the parser accepts the complete simulated message either way. This test exercises the parser alone.

With the verified GGUF and b13638 on your path, compare the real responses. Use new output paths. `direct.py` also sends the first prompt as raw token IDs to `/completion`. The last question repeats the first with streaming enabled.

```sh
python3 smoke.py Neutrino-2-Q5_0.gguf before.json
python3 direct.py Neutrino-2-Q5_0.gguf after.json
python3 answers.py before.json after.json
```

## Rebuild the conversion

Work from this directory in a fresh Linux x86-64 environment. The tested CPU path used CPython 3.12.13, NumPy 2.5.5, PyTorch 2.16.0+cpu, the pinned llama.cpp checkout above and the CPU functions in Fermion’s Linux wheel. The wheel stays on your machine. Read the upstream terms before downloading. The [decoder](https://github.com/danslo/neutrino2-vulkan/blob/b2f73316b31148bb974b6c102c0ff1600ea58b9e/convert_neutrino2_to_gguf.py) is third-party code. Inspect it and verify its digest before running.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python3 -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.16.0+cpu
python3 -m pip install --no-cache-dir numpy==2.5.5 transformers==5.27.1 tokenizers==0.23.3 huggingface_hub==2.8.0 safetensors==0.8.0 jinja2==3.1.6 pyyaml==6.0.5 tqdm==4.70.2
python3 -m pip download --no-deps --only-binary=:all: --no-cache-dir fermion-research==0.3.26
wheel=fermion_research-0.3.26-cp312-cp312-manylinux_2_28_x86_64.whl
echo "c60dfb33601522bc2feae40657cf3edf933578c82a3247119c41c56b51210bf8  $wheel" | sha256sum -c -
python3 -m pip install --no-deps "$wheel"
rev=8b242b071c7ff77d34a57c42deb4450d36ce7c27
hf download FermionResearch/Neutrino-2 neutrino-2-server.weights tokenizer.json config.json chat_template.jinja LICENSE.md LICENSE-APACHE-2.0.txt NOTICE --revision "$rev" --local-dir original
decoder=convert_neutrino2_to_gguf.py
curl -fLSs "https://raw.githubusercontent.com/danslo/neutrino2-vulkan/b2f73316b31148bb974b6c102c0ff1600ea58b9e/$decoder" -o "$decoder"
echo "14d54ab23d531bf15abe52fc138a84b2d35261203240d2b325ec137817f8610e  $decoder" | sha256sum -c -
export PYTHONPATH="$PWD/llama.cpp/gguf-py"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
python3 test_dense.py
python3 dense.py original "$decoder" output --plan
```

The 4.80 GB server weights and the 18.65 GB output require 23.45 GB together. Leave room for the environment and downloads too. On a filesystem with hard links the converter finishes without making another copy. It requires a new output directory, reserves 5 GiB by default and checks space during the conversion. Change `--keep-free` to adjust the reserve in GiB.

```sh
python3 check.py original "$decoder" compared.json
python3 prompts.py original inputs.json
cmp inputs.json references.json
python3 dense.py original "$decoder" output --keep-free 5
python3 audit.py output/Neutrino-2-Q5_0.gguf output/conversion.json "$BIN/libggml-base.so.1" audit.json
```

If a conversion stops, first check the original process has exited. Use the same software, files and command with `--resume` added to the conversion step. The converter verifies the input digests, header and completed tensors, then rewrites any unfinished tensor in the partial file. Keep the output directory private. Check the [file and tensor digests](../../data/neutrino-2/conversion.json) against your result. Math libraries and CPU features can affect rounding.

The converter decodes input and output tables in token order, in pieces of up to 1,024 rows, and processes one expert at a time. It preserves the model repository’s tokenizer and chat template. The wheel’s template has a different identity sentence. The resulting file contains Q5_0 experts, Q8_0 attention and vocabulary tensors and F32 side tensors. It omits the draft head and Fermion’s runtime.

## Rebuild the planner

From the same directory, use the project checkout at this release tag, b13638 sources, `BIN` and the original notices. The shape tool reads the header without loading tensors.

```sh
c++ -std=c++17 -O2 ../shape.cpp -Illama.cpp/ggml/include -L"$BIN" -Wl,-rpath,"$BIN" -lggml-base -o shape
LD_LIBRARY_PATH="$BIN" ./shape output/Neutrino-2-Q5_0.gguf shape.meta
python3 bundle_fit.py shape.meta original neutrino-fit.pyz
python3 viewer.py --offline neutrino-2.html
node --test ../../tests/neutrino.test.js
```

## Credits and terms

The [Fermion Community License 1.1](../../data/neutrino-2/LICENSE.md) governs Neutrino-2 and its derivatives, including the GGUF. It has commercial thresholds, registration requirements and restrictions on using the materials, outputs or activations to improve other language models. Preserve [Fermion’s notice](../../data/neutrino-2/NOTICE), [the upstream Apache 2.0 license](../../data/neutrino-2/LICENSE-APACHE-2.0.txt) and the [conversion notice](../../data/neutrino-2/CHANGES.txt). The original model is [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) by Thinking Machines Lab.

[Daniel Oliveira’s MIT-licensed work](LICENSE) provides the decoder and the dense layout. The [Which GGUF? code license](../../LICENSE) covers the new utilities. Neither the SDK nor the original weights are in the tools.
