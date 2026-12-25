# Run Loyal’s 7.60 GB Puli 1.5 GGUF on a Linux CPU

**Powered by Loyal Puli 1.5 by [Loyal](https://loyal.ai).** This independent kit adds Loyal’s TQ1_G patch to llama.cpp b13449. It contains the runtime, a launcher and the memory estimates. You supply [Loyal’s TQ1_G file](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B-GGUF/blob/1942c4667ec1ac4ba2c64513739f3b99390ab983/Loyal-Puli-1.5-30B-TQ1_G.gguf). Other GGUF formats need their own commands.

Use x86-64 Linux with AVX2, FMA, F16C, SSE4.2, glibc 2.34+, libstdc++ with GLIBCXX_3.4.30, libgomp and Bash. The CPU build has no CUDA, Metal or web UI. The model is for adults. Read [Loyal’s license](licenses/loyal/LICENSE-NAL.txt), the [base license](licenses/loyal/LICENSE) and [usage policy](licenses/loyal/USAGE_POLICY.md) before use. Keep the model credit visible.

## Check the memory first

From the extracted folder, try these commands before downloading the model.

```sh
./puli --version
./puli --plan
CTX=32768 KV=q8_0 ./puli --plan
```

With a 2,048-token context and F16 cache, one chat slot needs an estimated **7.22 GiB** for the model and buffers. Leave extra RAM for the process, OS and other apps. The separate `llama-fit-params` figure budgets for more output rows. Both come from the same model header. Neither figure measures process memory. [All 63 estimates in bytes](memory.csv)

## Give it a local file

If you have the file, set `MODEL` to its path. Otherwise the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) can download just that file and print its path.

```sh
MODEL="$(hf download LoyalAI/Loyal-Puli-1.5-30B-GGUF Loyal-Puli-1.5-30B-TQ1_G.gguf --revision 1942c4667ec1ac4ba2c64513739f3b99390ab983)"
export MODEL
./puli --verify
./puli 'What is the capital of Australia? One word.'
```

The check reads all 7,603,581,504 bytes once. Look for `Bundle and GGUF checksums matched.` The launcher checks the smaller header on each start. The chat and API run offline. Use `./puli` with no arguments for an interactive session.

The launcher sets low reasoning effort. One quoted question uses greedy decoding. The default reply budget of 512 tokens includes reasoning. If the answer stops early, try `LIMIT=1024 ./puli 'Your question'` and allow space for the prompt too.

## Use a local API

```sh
THREADS=4 CTX=8192 KV=q8_0 ./puli --server
```

Powered by Loyal Puli 1.5 by [Loyal](https://loyal.ai). Once the server is ready, run this in another terminal.

```sh
curl -i http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is the capital of Australia? One word."}],"temperature":0,"max_tokens":512}'
```

Read the final answer in `choices[0].message.content`. Check the `X-Model-Credit` header and show the credit alongside the output in your client. The server binds to loopback with one slot and no authentication. Use it only on a trusted machine. Stop it with Ctrl+C.

### Check the server with nine requests

Keep the server running. In another terminal, open the extracted folder and run the following command with Python 3.10 or later. It needs no extra packages.

```sh
python3 -I check.py --port 8080 > checks.json
```

The check sends eight short questions and streams the addition question a second time. It checks the credit header and input token count before scoring. The JSON file records matches, final answer hashes, elapsed time and token counts. It excludes the text of the replies. A mismatch counts as a result. A connection error or incomplete stream stops the check.

To try the same three-code lookup as [the A100 test](https://paul-cch.github.io/which-gguf/recall/), start the server with `CTX=4096` or higher and download [three-codes.pyz](https://github.com/paul-cch/which-gguf/releases/download/three-codes-v1.0.0/three-codes.pyz). Check the token count before asking the model for an answer.

```sh
python3 -I three-codes.pyz --published 2048
python3 -I three-codes.pyz --published 2048 --run --timeout 1200
```

The number 2048 identifies a fixed text. The chat template in your GGUF can change how many tokens that text uses. The tool reserves 512 more positions for the reply. A 2,048-position slot is too small for this test.

## Settings

| Variable | Choices | Default |
| --- | --- | --- |
| `MODEL` | Path to Loyal’s exact TQ1_G file | `./Loyal-Puli-1.5-30B-TQ1_G.gguf` in the current folder |
| `THREADS` | 1 through 128 | 4 |
| `CTX` | Powers of two from 2,048 to 131,072 including the reply | 2,048 |
| `KV` | `f16`, `q8_0`, `q4_0` or a key:value pair such as `q8_0:q4_0` | `f16` |
| `LIMIT` | Chat token cap below `CTX`. For the API use `max_tokens` instead. | 512 |
| `PORT` | Local server port | 8080 |

A smaller cache may change the answer. The allocation checks say how much space each layout reserves. They don’t establish quality at long context.

[Build instructions](https://github.com/paul-cch/which-gguf/tree/puli-tq1g-v1.0.0/tools/puli/ternary) · [Changes and credits](NOTICE.txt) · [Compare the other Puli files](https://paul-cch.github.io/which-gguf/loyal-puli-1-5/)
