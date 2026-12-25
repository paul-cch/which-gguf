# Serve Loyal Puli 1.5 or 1.0 on a Linux CPU

Use an existing 7 GB packed download with a local OpenAI Chat Completions client. The server also reads the 19.25 GB Q4_K_M GGUF for either release and the 8.51 GB AVX2 layout for Puli 1.0. Choose one layout. All prompts stay on the host.

For a Puli 1.5 folder that includes `puli_mlx.py`, install [CPU runner 0.3.1](../../../puli-cpu/). The 0.2.0 server’s missing-package message mentions the older 0.3.0 wheel. That wheel predates Loyal’s new checksum list. The 0.3.1 wheel accepts both lists and checks every required file.

[Get the 64 KB server, client and tests](https://github.com/paul-cch/which-gguf/releases/tag/puli-api-v0.2.0) · [Puli 1.5 guide](https://paul-cch.github.io/which-gguf/loyal-puli-1-5/) · [Puli 1.0 guide](https://paul-cch.github.io/which-gguf/loyal-puli-30b/#layout=original&run=api&files=folder)

| Model | Local model ID | Read before use |
| --- | --- | --- |
| Loyal Puli 1.5 | `loyal-puli-1.5-30b` | [License](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/blob/a3a0fa4d2e87904e685058327d790f532a07efcf/LICENSE-NAL.txt) and [usage policy](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/blob/a3a0fa4d2e87904e685058327d790f532a07efcf/USAGE_POLICY.md) |
| Loyal Puli 30B (1.0) | `loyal-puli-30b` | [License](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/c3f0671a235f6a97c7be62a547ed7cb2117b607a/LICENSE-NAL.txt) and [usage policy](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/c3f0671a235f6a97c7be62a547ed7cb2117b607a/USAGE_POLICY.md) |

Powered by Loyal Puli 1.5 by [Loyal](https://loyal.ai) or Loyal Puli 30B by [Loyal](https://loyal.ai) with the original files. The CPU runner packs the weights for AVX2 and quantizes activations. The GGUF conversions are based on Loyal Puli 1.5 or Loyal Puli 30B by [Loyal](https://loyal.ai), restored and requantized to mixed Q4_K_M. The AVX2 repack is based on Loyal Puli 30B by [Loyal](https://loyal.ai). These are independent community tools.

Both models are intended for adults. Sections 10 and 11 cover attribution and restrictions involving Anthropic products. Do not integrate Puli with those products. The server prints the model credit at startup and sends it in the `X-Model-Credit` response header. If you build a UI, keep that credit visible next to the model selector or output.

## Start the server

Use a trusted directory on a single-user Linux machine. The server binds to `127.0.0.1` and accepts local requests without a key by default. [Set a key](#access-on-a-shared-computer) before starting on a shared machine. Keep the port local.

Download and verify the program. It contains the API and Waitress 3.0.2. The model files and inference engine are separate.

```sh
curl -fsSL https://github.com/paul-cch/which-gguf/releases/download/puli-api-v0.2.0/puli-server.pyz -o puli-server.pyz &&
echo 'b27d7733580cb7452b165b67a8d9902bf60a702de79f28b87f89689cefdcba9f  puli-server.pyz' | sha256sum --check -
```

### Original or mapped weights

Use [uv](https://docs.astral.sh/uv/) on x86-64 Linux with AVX2, FMA, glibc 2.34 or later and GNU OpenMP. Start with at least 10 GiB of available RAM. Long prompts can use more. Replace `./Puli1.5` with the directory containing the [1.5](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B) or [1.0](https://huggingface.co/LoyalAI/Loyal-Puli-30B) packed files, license and checksums. The server identifies the version from the checksum list and verifies the files it uses.

```sh
wheel='https://github.com/paul-cch/which-gguf/releases/download/puli-cpu-v0.3.1/which_gguf_puli_cpu-0.3.1-cp312-cp312-linux_x86_64.whl#sha256=90c86902c953bf9de97eb8170aa449920af0368569511dba93b557b905a46c4d'
uv run --no-project --python 3.12 --with "$wheel" python3 -I puli-server.pyz --compact --model-dir "./Puli1.5"
```

The compact mode maps the original weights read-only. Omit `--compact` to repack them once in RAM for repeated use. If the weights cannot stay in memory, paging can make even a short answer take minutes. For another source, replace everything after `puli-server.pyz` in the command.

| Where are the weights? | Arguments |
| --- | --- |
| Original 1.0 files in a folder | `--compact --model-dir "./Puli"` |
| [Mapped AVX2 files for 1.0](https://huggingface.co/paulccg/Loyal-Puli-30B-AVX2) | `--mapped --model-dir "./Puli-AVX2"` |
| 1.5 in the default puli-cpu cache | `--release 1.5 --compact` |
| 1.0 in the default puli-cpu cache | `--release 1.0 --compact` |
| Mapped files in the default puli-cpu cache | `--mapped` |
| First download of the original | `--release 1.5 --download --compact` or `--release 1.0 --download --compact` |
| First download of the mapped layout | `--mapped --download` |

For a first download, leave 11 GiB free on the cache drive. Omit `--download` on later runs. Without a local folder or release selection, the server uses Puli 1.0. Both releases support 8,192 tokens here, including the template, history and reply.

### GGUF with llama.cpp

Use Python 3.11 or later and [llama-server b13638](https://github.com/ggml-org/llama.cpp/releases/tag/b13638). Put the binary on PATH or specify `--llama-server /path/to/llama-server`. Point to the exact mixed Q4_K_M file for [1.5](https://huggingface.co/paulccg/Loyal-Puli-1.5-30B-GGUF) or [1.0](https://huggingface.co/paulccg/Loyal-Puli-30B-GGUF). The server checks its size and SHA-256 before starting a CPU-only process on a private Unix socket. It uses a 2,048-token context with F16 cache.

```sh
python3 -I puli-server.pyz --gguf "./Puli-GGUF/Loyal-Puli-1.5-30B-Q4_K_M.gguf"
```

For 1.0, use `Loyal-Puli-30B-Q4_K_M.gguf`. On eight short 1.0 terminal prompts at 2K, peak process memory reached [18.16 GiB](../../../data/puli-comparisons.csv). The 1.5 [allocation estimate](https://paul-cch.github.io/which-gguf/loyal-puli-1-5/) is 18.13 GiB. Allow extra room for the server and OS. Neither figure measures peak API memory.

## Ask a question

Wait for `Ready`. Keep that terminal open. Run this request in a second terminal on the same machine. For 1.0, replace `loyal-puli-1.5-30b` with `loyal-puli-30b`. The example uses the default port without a key. The `-i` option shows the credit in the response headers.

```sh
curl --noproxy '*' -iN http://127.0.0.1:8123/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"loyal-puli-1.5-30b","messages":[{"role":"user","content":"What is 17 + 25? Reply with just the number."}],"stream":true,"max_tokens":16,"temperature":0,"seed":44}'
```

Omit `"stream":true,` for a single JSON response. Stop the server with Ctrl+C. Use `--port` to change the port and `--threads` to change CPU parallelism. The default uses up to four CPU threads.

### Python client

Save [chat.py](chat.py) and run it with the OpenAI Python package. It connects only to the loopback address, ignores proxy settings and prints the server’s model credit. It sends one question and prints the streamed reply. It needs no OpenAI account or cloud API key.

```sh
uv run --no-project --python 3.12 --with openai==3.76.1 python3 -I chat.py
```

### Access on a shared computer

Create a random, local-only key in your password manager. Use 16 to 256 printable ASCII characters without spaces. Use the same key in the server and client shells. In Bash, run the following in **each** terminal before starting the programs. The prompt hides the key.

```bash
read -r -s -p 'Local Puli key: ' PULI_API_KEY && export PULI_API_KEY
printf '\n'
```

The Python client and [check.py](check.py) read this variable. For a key-protected server, use one of those clients or send a bearer authorization header from your own local client. The curl example above will receive HTTP 401. Unset the variable when finished. Do not reuse a cloud credential.

## Supported requests

| Endpoint | Behavior |
| --- | --- |
| `GET /health` | Readiness, busy flag and layout |
| `GET /v1/models` | Model ID, context length, layout and credit |
| `POST /v1/chat/completions` | One text answer as JSON or a stream of server-sent events |

Send the model ID returned by `/v1/models`. Supply any history with each request. An optional system message can precede alternating user and assistant messages ending with a user message. Use plain strings or text parts. The template uses the low reasoning setting for the selected release and opens the visible answer channel. Both engines use the server’s startup date when the template calls for the current date.

- Set `max_tokens` or `max_completion_tokens` to limit the reply. The default is 128 tokens. History and this limit must fit in the context.
- Use `temperature` from 0 to 2, default 0. An optional integer `seed` can range from 0 to 4294967294.
- For streaming token counts, set `"stream_options":{"include_usage":true}` with `"stream":true`.
- One generation can run at a time. HTTP 429 means the slot is busy. Wait until it is free.
- The API accepts up to 128 messages and a 512 KiB JSON body. It rejects browser origins, chat control markers, images, tools, custom stops and unsupported sampling options. It has no Responses API or server-side conversation storage. Use a trusted local client.

## What we verified

[Version 0.2.0 results](../../../data/puli-api-v0.2.0.json) record direct and streamed requests against the compact 1.5, GGUF 1.5, compact 1.0 and in-memory 1.0 layouts. The test asks for 17 + 25 twice and then supplies a short history about Italy before asking “And Japan?” It checks usage counts, credits, missing-key rejection and unsupported tools. These two questions test the interface. They cannot establish general model quality.

I repeated [the three compact 1.5 requests](../../../data/puli-1.5-api-compact-v0.3.1.json) with CPU runner 0.3.1 and [Loyal’s updated download](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/tree/0a1513241ed08e53fcc3e6695f7bb0b69249c4a4). The API returned 42 with and without streaming, then Tokyo on the question with history. Authentication checks passed. The server opens the answer channel directly, as in the [short retrieval test](../#short-retrieval-test).

For both releases we compared native and llama.cpp token IDs on ten inputs including Unicode and conversation history. The 1.0 API now supplies the same date to both engines. For 1.0 GGUF and the mapped layout, the [earlier nine requests](../../../data/puli-api.json) used version 0.1.0. We did not repeat generation on those two layouts with 0.2.0.

Run the same checks against a running server. Inspect `matched`, `stream_matches_direct` and `checked_auth` in the printed JSON. The checker tests authentication only when you set a key.

```sh
python3 -I check.py
```

We separately checked the OpenAI Python client 3.76.1 against a deterministic test backend. Tests covered Unicode streaming, model listing, token counts, credit, authentication and overlapping requests. We used the Python standard library for the requests to real models.

## Rebuild the archive

From this directory, use Python 3.12 and the original [Waitress 3.0.2 wheel](https://pypi.org/project/waitress/3.0.2/#files). The builder verifies the wheel digest and bundles its unchanged Python sources and license. These tests need no weights.

```sh
python3 -m unittest discover -s . -p 'test_app.py'
python3 bundle.py waitress-3.0.2-py3-none-any.whl --out puli-server.pyz
```
