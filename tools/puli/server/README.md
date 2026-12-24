# Serve Loyal Puli 30B on a Linux CPU

Use the original 7 GB download with a local OpenAI Chat Completions client. The server also reads the 8.51 GB AVX2 layout or the 19.25 GB llama.cpp conversion. Choose one. If you have the files, you can skip the model download.

[Choose files and copy a command](https://paul-cch.github.io/which-gguf/loyal-puli-30b/#layout=original&run=api&files=folder) · [Download the server, client and tests](https://github.com/paul-cch/which-gguf/releases/tag/puli-api-v0.1.0) · [Nine real requests](../../../data/puli-api.json)

**Powered by Loyal Puli 30B by [Loyal](https://loyal.ai)** with the original files. The CPU runner packs the weights for AVX2 and quantizes activations. **Based on Loyal Puli 30B by [Loyal](https://loyal.ai)** with the AVX2 repack or the restored and requantized Q4_K_M GGUF. These are independent community tools.

Read the [model license](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/4050012f91e3fb088446b4938b4fbb3553564bc0/LICENSE-NAL.txt) and [usage policy](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/4050012f91e3fb088446b4938b4fbb3553564bc0/USAGE_POLICY.md) before use. The model is intended for adults. Sections 10 and 11 cover attribution and restrictions involving Anthropic products. Do not integrate Puli with those products. The server includes the model credit in the `X-Model-Credit` response header. If you build a UI, keep that credit visible next to the model selector or output.

## Start the server

Use a trusted directory on a single-user Linux machine. The server binds to `127.0.0.1` and accepts local requests without a key by default. [Set a key](#access-on-a-shared-computer) before starting on a shared machine. Keep the port local.

Download and verify the 63 KB program. It contains the API and Waitress 3.0.2. The model files and inference engine are separate.

```sh
curl -fsSL https://github.com/paul-cch/which-gguf/releases/download/puli-api-v0.1.0/puli-server.pyz -o puli-server.pyz &&
echo 'a050ee468ce053b10ccd3bbd31bdb183347ec0ebe7d62f2355e6a6b17887dfca  puli-server.pyz' | sha256sum --check -
```

### Original or mapped weights

Use [uv](https://docs.astral.sh/uv/) on x86-64 Linux with AVX2, FMA, glibc 2.34 or later and GNU OpenMP. Start with at least 10 GiB of available RAM. Long prompts can use more. Replace `./Puli` with the directory containing [Loyal’s original files](https://huggingface.co/LoyalAI/Loyal-Puli-30B/tree/4050012f91e3fb088446b4938b4fbb3553564bc0), including the license and checksums.

```sh
wheel=https://github.com/paul-cch/which-gguf/releases/download/puli-cpu-v0.1.0/which_gguf_puli_cpu-0.1.0-cp312-cp312-linux_x86_64.whl
uv run --no-project --python 3.12 --with "$wheel" python3 -I puli-server.pyz --model-dir "./Puli"
```

For another source, replace the final `--model-dir "./Puli"` in the command.

| Where are the weights? | Arguments |
| --- | --- |
| [Mapped AVX2 files](https://huggingface.co/paulccg/Loyal-Puli-30B-AVX2) in a folder | `--mapped --model-dir "./Puli-AVX2"` |
| Original files in the default puli-cpu cache | Omit both the flag and the path |
| Mapped files in the default puli-cpu cache | `--mapped` |
| First download of the original | `--download` |
| First download of the mapped layout | `--mapped --download` |

For a first download, leave 11 GiB free on the cache drive. Omit `--download` on later runs. Both layouts support 8,192 tokens in total, including the template, history and reply. The AVX2 runner checks the files at startup.

### GGUF with llama.cpp

Use Python 3.11 or later and [llama-server b13638](https://github.com/ggml-org/llama.cpp/releases/tag/b13638). Put the binary on PATH or specify `--llama-server /path/to/llama-server`. Point to the [exact mixed Q4_K_M file](https://huggingface.co/paulccg/Loyal-Puli-30B-GGUF). The server checks its SHA-256 before starting a CPU-only process on a private Unix socket. It uses a 2,048-token context with F16 cache.

```sh
python3 -I puli-server.pyz --gguf "./Puli-GGUF/Loyal-Puli-30B-Q4_K_M.gguf"
```

On eight short terminal prompts at 2K, peak process memory reached 18.16 GiB. Allow extra room for the server and OS. See the [terminal measurements](../../../data/puli-comparisons.csv). We did not measure peak API memory.

## Ask a question

Wait for `Ready`. Keep that terminal open. Run this request in a second terminal on the same machine. The example uses the default port without a key. The `-i` option shows the credit in the response headers.

```sh
curl --noproxy '*' -iN http://127.0.0.1:8123/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"loyal-puli-30b","messages":[{"role":"user","content":"What is 17 + 25? Reply with just the number."}],"stream":true,"max_tokens":16,"temperature":0,"seed":44}'
```

The example streamed `42` on each layout in our test. Omit `"stream":true,` for a single JSON response. Stop the server with Ctrl+C. Use `--port` to change the port and `--threads` to change CPU parallelism. The default uses up to four CPU threads.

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

Use `loyal-puli-30b` as the model ID. Supply any history with each request. An optional system message can precede alternating user and assistant messages ending with a user message. Use plain strings or text parts. The template uses low reasoning strength and opens the visible answer channel.

- Set `max_tokens` or `max_completion_tokens` to limit the reply. The default is 128 tokens. History and this limit must fit in the context.
- Use `temperature` from 0 to 2, default 0. An optional integer `seed` can range from 0 to 4294967294.
- For streaming token counts, set `"stream_options":{"include_usage":true}` with `"stream":true`.
- One generation can run at a time. HTTP 429 means the slot is busy. Wait until it is free.
- The API accepts up to 128 messages and a 512 KiB JSON body. It rejects browser origins, chat control markers, images, tools, custom stops and unsupported sampling options. It has no Responses API or server-side conversation storage. Use a trusted local client.

## What we verified

On x86-64 Linux with Python 3.12.3 and four CPU threads, [check.py](check.py) sent three requests to each layout. Each returned 42 for 17 + 25, both directly and by stream. Each then returned Tokyo for a streamed follow-up after the client supplied a short history about Italy. The checker compared each pair of direct and streamed answers byte for byte and checked usage counts, credits, missing-key rejection and unsupported tools. [Results and binary hashes](../../../data/puli-api.json)

Run the same checks against a running server. Inspect `matched`, `stream_matches_direct` and `checked_auth` in the printed JSON. The checker tests authentication only when you set a key. These two questions test the interface. They cannot establish general model quality.

```sh
python3 -I check.py
```

We separately checked the OpenAI Python client 3.76.1 against a deterministic test backend. Tests covered Unicode streaming, model listing, token counts, credit, authentication and overlapping requests. We used the Python standard library for the nine requests to real models.

## Rebuild the archive

From this directory, use Python 3.12 and the original [Waitress 3.0.2 wheel](https://pypi.org/project/waitress/3.0.2/#files). The builder verifies the wheel digest and bundles its unchanged Python sources and license. These tests need no weights.

```sh
python3 -m unittest discover -s . -p 'test_app.py'
python3 bundle.py waitress-3.0.2-py3-none-any.whl --out puli-server.pyz
```
