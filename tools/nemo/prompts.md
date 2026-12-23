# Does llama.cpp send Mistral 5 Nano the same tokens as mistral-common?

Two downloads can have the same model name and different chat templates. This test compares the **actual input token IDs** produced by llama.cpp’s server libraries with a reference from Mistral. It stops before the model reads the prompt. It does not measure answer quality, judge a tool call or run any tools.

## Protocol

1. Use [31 text builds from eight publishers](sources.json). On 23 December 2026, look for public, ungated repositories named `NemoChonk-Nano-95B-A7B-Preview-GGUF` with at least 18,000 Hub downloads that credit the original Mistral checkpoint and use the `nemochonk` architecture in b13638. The [collector](../collect.py) takes one complete file set per recognized quantization. Also include ox-ox’s two-part build with its embedded MTP layer. Count each build, including any without a template. These repositories contain many copies of the same templates.
2. Use [40 synthetic histories](cases.py), eight in each group. They cover single messages, chat history, tool menus, returned tool results and conversations spanning multiple tool calls or turns. Include different scripts, decomposed Unicode, whitespace, nested JSON, parallel calls, notes in the assistant history and a tool no longer offered. Every message has plain text or null content. No remote resources or media are accepted.
3. For each history, omit the reasoning setting once, then set it to low, high and max. This gives 160 requests. With the pinned Mistral tokenizer, omitting the setting produces the same tokens as high in all 40 histories. Report by setting as well as over all requests. Treat them as repeated variations of 40 examples.
4. Use [mistral-common 1.13.1](https://pypi.org/project/mistral-common/1.13.1/) and the [pinned Mistral tokenizer](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/001e8a39c5a0559a4da5683056bcc5547f0a2a18/tekken.json). Feed each body to `ChatCompletionRequest.from_openai` and encode with `MistralTokenizer.encode_chat_completion`. All 160 fixtures passed this reference step. Before comparing the builds, two separate “Hello!” checks matched Unsloth’s UD-IQ2_XXS with the default and low settings.
5. For each GGUF, load only its tokenizer and chat template. Use [llama.cpp b13638](https://github.com/ggml-org/llama.cpp/tree/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098/tools/server) on Linux x86-64. The [C++ harness](render.cpp) calls the same `oaicompat_chat_params_parse` and `tokenize_chat_prompt` functions as the server. Keep Jinja, default thinking detection, prompt hints, special-token parsing and assistant prefill enabled. Use each build’s own template or the library fallback by default. Label any later override separately.
6. Count a match only when every ID, including any beginning-of-sequence token, agrees in order and length. Report a different sequence and a rejected request separately. Save token counts, SHA-256 of little-endian uint32 IDs and the zero-based first differing position. A missing suffix first differs at the length of the shorter sequence. Report the exact totals without treating copies of templates or repeated requests as independent samples. Show missing or rejected cases explicitly.

A mismatch can be a space in serialized JSON, a template choice, tokenizer behavior or a larger structural difference. It cannot alone establish a model error. A match does not prove that the server will parse generated calls correctly.

## Reproduce

Use Python 3.12, CMake and a C++17 compiler. Extract the prebuilt CPU libraries into `$WORKDIR/official` from the [b13638 release](https://github.com/ggml-org/llama.cpp/releases/tag/b13638). The [model terms](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/001e8a39c5a0559a4da5683056bcc5547f0a2a18/LICENSE.md) include conditions for model-as-a-service businesses and organizations with over US$1 billion in annual revenue. Keep the notice with the tokenizer.

```bash
export WORKDIR="$PWD/.work"
export LLAMA_LIB_DIR="$WORKDIR/official"
export LD_LIBRARY_PATH="$LLAMA_LIB_DIR"
mkdir -p "$WORKDIR/nemo"
bash tools/build-planner.sh
bash tools/nemo/build-render.sh

python3 -m venv "$WORKDIR/nemo/venv"
py="$WORKDIR/nemo/venv/bin/python3"
"$py" -m pip install mistral-common==1.13.1
base=https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/resolve/001e8a39c5a0559a4da5683056bcc5547f0a2a18
curl -fL "$base/LICENSE.md" -o "$WORKDIR/nemo/LICENSE.md"
curl -fL "$base/tekken.json" -o "$WORKDIR/nemo/tekken.json"
"$py" tools/nemo/oracle.py "$WORKDIR/nemo/tekken.json" "$WORKDIR/nemo/oracle.json"
"$py" tools/nemo/prompts.py --renderer "$WORKDIR/nemo/render" \
  --reference "$WORKDIR/nemo/oracle.json" --out "$WORKDIR/nemo/defaults"
```

The planner build checks out the matching C++ headers and builds the prefix reader. The runner uses bounded HTTP ranges to read pinned file headers. Use a filesystem that supports sparse files. The expected reference digest is `a827147b1275cdeb6b417a1fa665baa334288295c3297aaa57d90da08efa3278`. The output directory holds individual checkpoints and `prompts.csv`. After an interruption check that the process has exited, then add `--resume` to skip complete checkpoints. Use a new directory and `--override path/to/template.jinja` to test a different template.
