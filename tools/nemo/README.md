# Mistral 5 Nano GGUF checker

[Check a file in your browser](https://paul-cch.github.io/which-gguf/mistral-5-nano/) · [Get the offline kit](https://github.com/paul-cch/which-gguf/releases/tag/nemo-v1.1) · [See the original protocol](https://github.com/paul-cch/which-gguf/blob/0500ed1b1ce60913f18cb46864bab73941bd5e0b/tools/nemo/prompts.md)

If tools disappear from a NemoChonk Nano 95B A7B Preview prompt, check the chat template first. In one [Xylolabs revision](https://huggingface.co/Xylolabs/NemoChonk-Nano-95B-A7B-Preview-GGUF/tree/34620bd5bb17acf74fd73ffdcd99f38c95f44867), all seven GGUF builds lacked a template. On llama.cpp b13638 the fallback left out the supplied tool descriptions in all 224 tool-menu cases. The question about the weather in Lisbon took 27 tokens. With the weather function and reasoning setting in place it took 114.

## Repeated calls

Unsloth’s UD-IQ2_XXS and UD-Q4_K_XL have the same template digest in this sample. That template [kept three earlier reasoning labels](https://paul-cch.github.io/which-gguf/tool-calls/loops/#template=nemo) even with `--no-reasoning-preserve` in b13638. We checked prompt formatting only. You can [find repeated calls locally](https://paul-cch.github.io/which-gguf/tool-calls/loops/) or [pause a run in Pi](https://paul-cch.github.io/which-gguf/tool-calls/loops/#guard).

## Fix a missing template

1. [Check your build](https://paul-cch.github.io/which-gguf/mistral-5-nano/#check) or use the local checker below. If the default already matches, keep it.
2. Extract [nemo-template.zip](https://github.com/paul-cch/which-gguf/releases/download/nemo-v1.1/nemo-template.zip) in the directory where you run `llama-server`. It includes the [unmodified b13638 template](https://github.com/ggml-org/llama.cpp/blob/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098/models/templates/mistralai-NemoChonk.jinja) and notices.
3. Restart the server with these options added to your command. Keep your original model, memory and device flags.

```sh
--jinja --chat-template-file mistralai-NemoChonk.jinja
```

The `--special` option changes how the server displays output. It leaves the input template alone. If the command runs from another directory, give the full path to the Jinja file.

## Test your running server or file

Save [nemo-check.pyz](https://github.com/paul-cch/which-gguf/releases/download/nemo-v1.1/nemo-check.pyz) and run it with Python 3.10 or later. It needs only the standard library. Choose the commands that apply to you.

```sh
python3 -I nemo-check.pyz --port 8080 --quick
python3 -I nemo-check.pyz --port 8080 --json
python3 -I nemo-check.pyz --socket /path/to/llama.sock
python3 -I nemo-check.pyz --model first.gguf
python3 -I nemo-check.pyz --model first.gguf --full-hash
python3 -I nemo-check.pyz --save-template new-directory
```

* `--quick` tries five fixed requests. The full run tries 160. Only `--port` and `--socket` make requests, to 127.0.0.1 or a local Unix socket. For a server with authentication, set `NEMO_CHECK_API_KEY` privately and pass `--with-key`. The client skips proxies and redirects.
* The [checker](check.py) compares the token IDs reconstructed from `/apply-template` and `/tokenize` with Mistral’s IDs. It also checks the count from `/v1/chat/completions/input_tokens`. Your server must support these routes. The checker never asks for generation or invokes a tool. A mismatch, rejection or unknown file gives a nonzero exit.
* `--model` compares size and header SHA-256. Use part one of a split model. The Unsloth and Me-Daniel IQ2_XXS files have identical headers and sizes but different file hashes. Add `--full-hash` to read the entire first file and distinguish them. This still leaves any other parts unchecked.
* `--save-template` creates a new directory. It includes the same template and notices as the ZIP. You can also download the self-contained [HTML checker](https://github.com/paul-cch/which-gguf/releases/download/nemo-v1.1/mistral-5-nano.html) to use without a connection.

### SHA-256

| File | Digest |
| --- | --- |
| `nemo-check.pyz` | `5ba6d9b53c51396cbb645b7a26457c771ec312834a4a6e730171666fbdb873b3` |
| `nemo-template.zip` | `7efe8024b4fd8be936fb3a146d1953b7c457372cf5500c151e445f4aca2a2c4e` |
| `mistralai-NemoChonk.jinja` | `4cd6d842cba2a13e460a2049cc8ced4a0dfcae4daf37648e20240170dc368986` |
| `mistral-5-nano.html` | `a9a769bbd255bb0de04a93a4ec0780e89be84421045579d8d559e93974b6e9f2` |

## Compare three vision files

[Open the image comparison](https://paul-cch.github.io/which-gguf/mistral-5-nano/?build=unsloth%2FUD-IQ2_XXS&ctx=4096&kv=f16&vision=7&cap=256#images) to see what the encoder adds to your plan. At a 256-token image limit, [Mixed](https://huggingface.co/paulccg/NemoChonk-Nano-95B-A7B-Preview-mmproj-GGUF) adds **1,122 MiB**, ggml-org Q8_0 adds 1,841 MiB and Unsloth BF16 adds 3,317 MiB. Select a chart or photo to compare the image vectors. All 28 tests used the same limit. Changing it updates the planned memory. We haven’t tested generated answers.

[Rebuild the 1 GiB projector](fit.md) · [18 memory plans](../../data/nemo-fit-plans.csv) · [56 image comparisons](../../data/nemo-features.csv)

## What the tests establish

The [C++ comparison](render.cpp) uses the b13638 server libraries and real GGUF tokenizers. It checks every input ID directly, including the first token. The [local HTTP checker](check.py) reconstructs the IDs through public routes because a running server exposes only the input count for a chat completion.

| Embedded template | Builds | Exact matches by default | With the b13638 template |
| --- | ---: | ---: | ---: |
| Present | 24 | 3,840 / 3,840 | 3,840 / 3,840 |
| Absent | 7 | 0 / 1,120 | 1,120 / 1,120 |

The 40 [histories](cases.py) cover plain text, conversation history, available tools, returned results and chains of calls. Default and high effort produced identical reference IDs, leaving 120 distinct sequences. The 24 embedded templates had four distinct hashes. Treat repeated templates and prompts as related observations. Other revisions, media, generated answers and correct tool execution remain outside the test.

The [CPU calculator](https://paul-cch.github.io/which-gguf/mistral-5-nano/#memory) covers 28 of the 31 builds. It uses one slot, four threads, batch 512, microbatch 128, Flash Attention on and repacking off. Compare ten context sizes from 2,048 to 1,048,576 tokens, three target KV formats and optional drafting. There are 840 baselines and 3,360 active plans across three embedded and 25 separate draft combinations. The separate drafts come from the same revision as the target. Each active plan counts the shared CPU compute reservation once. The image encoder adds a separate estimate. Keep extra RAM for the runtime, file mappings and OS.

The b13638 CPU loader rejected `output_norm.weight` on three Magnitude builds. The Magnitude BF16 projector failed a tensor type check. The tool excludes their memory estimates. Another runtime could support those files. Loading shapes on a CPU cannot predict generation speed, peak memory, GPU fit or answer quality.

## Reproduce the tables

Use Linux with a sparse-file filesystem. Review the [upstream terms](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/001e8a39c5a0559a4da5683056bcc5547f0a2a18/LICENSE.md) and publisher cards first. The model license has special conditions for model hosting and for organizations with annual revenue over US$1 billion. The checker contains neither model weights nor Mistral’s tokenizer.

From a clean checkout, follow the [protocol setup and default run](prompts.md#reproduce). Keep the same shell and working directory. Use the official Linux x86-64 CPU libraries with the Haswell backend. The scripts fetch bounded header ranges, which can include a small part of a tensor. Never run inference on their sparse files.

```bash
export GGML_BACKEND_PATH="$LLAMA_LIB_DIR/libggml-cpu-haswell.so"
"$py" -m pip install -r tools/requirements.txt
"$py" tools/nemo/prompts.py --renderer "$WORKDIR/nemo/render" \
  --reference "$WORKDIR/nemo/oracle.json" --out "$WORKDIR/nemo/override" \
  --override "$WORKDIR/llama.cpp/models/templates/mistralai-NemoChonk.jinja"
"$py" tools/nemo/summarize.py "$WORKDIR"

bash tools/mtp/build.sh
bash tools/nemo/build-context.sh
bash tools/vision/build.sh
"$py" tools/nemo/grid.py --out "$WORKDIR/nemo/grid"
"$py" tools/nemo/vision.py --out "$WORKDIR/nemo/vision.csv"
"$py" tools/nemo/export.py --grid "$WORKDIR/nemo/grid/memory.csv" \
  --vision "$WORKDIR/nemo/vision.csv" --write

"$py" tools/nemo/bundle.py "$WORKDIR" --out dist/nano
cmp dist/nano/nemo-template.zip docs/mistral-5-nano/nemo-template.zip
cmp dist/nano/nemo-check.pyz docs/mistral-5-nano/nemo-check.pyz
"$py" tools/nemo/offline.py --out dist/nano/mistral-5-nano.html
```

The ZIP archives use DEFLATE, so compressed bytes can differ between library versions. Compare the extracted files if needed. [Prompt comparisons](../../data/nemo-prompts.csv), [CPU plans](../../data/nemo-plans.csv) and [vision plans](../../data/nemo-vision.csv) are also available as Parquet on [Hugging Face](https://huggingface.co/datasets/paulccg/which-gguf). The first differing token position is zero-based. The override column is empty for the default run.
