# Does the same prompt fit your model?

Puli counts **2,048 tokens** in the shortest of our four test files. SmolLM2 counts **3,586**. A 512-token answer would take SmolLM2 two tokens past a 4,096-token slot. Check the count with your own tokenizer before starting inference.

[Open the comparison](https://paul-cch.github.io/which-gguf/recall/#counter) · [28 counts with model revisions](counts.csv) · [Puli A100 results](long.md) · [Python source](local_recall.py)

## Count the four prompts

Use Python 3.11 or later and a recent [llama-server](https://github.com/ggml-org/llama.cpp/blob/b13638/tools/server/README.md) with a single local chat model. The tool uses the Python standard library. The first download needs internet access. You can run the remaining commands offline.

```sh
curl -fLsS https://github.com/paul-cch/which-gguf/releases/download/three-codes-v1.0.0/three-codes.pyz -o three-codes.pyz
printf '%s\n' 'fbd5d5ac380eaf33384b7bed7d063d017a2b52226577013bc1e2430209085173  three-codes.pyz' | sha256sum -c -
```

Check for `three-codes.pyz: OK`. On macOS, use `shasum -a 256 -c -` in place of `sha256sum -c -`. You can also [extract the offline kit](https://github.com/paul-cch/which-gguf/releases/download/three-codes-v1.0.0/three-codes.zip) and work inside its folder.

If you already have a trusted llama-server running on this machine, keep it. Otherwise start one in a terminal, replacing the path with your chat model. Use a private machine because this example has no authentication. Leave the server running for the test.

```sh
llama-server --offline -m ./model.gguf --host 127.0.0.1 --port 8080 -np 1 -c 4096 --no-context-shift
```

In a second terminal, run one of these commands. The first prints a table. The second saves the same information for the [comparison page](https://paul-cch.github.io/which-gguf/recall/#counter). Open `counts.json` there or use the offline copy of `index.html`.

```sh
python3 -I three-codes.pyz --compare
python3 -I three-codes.pyz --compare --json > counts.json
```

The check sends four synthetic lists to the server’s token counter, including one list with 99,980 rows. It requests no generated text. Counting may take several minutes. A count above the context limit is useful because it tells you how much the file exceeds that limit. It does not show that the model can read the entire file.

## Run one lookup

The following example makes a new list for a 2,048-token budget. It reserves 512 tokens for reasoning and the answer. The first command only counts. The second asks for one response to the same input.

```sh
python3 -I three-codes.pyz --ctx 2048 --seed 41
python3 -I three-codes.pyz --ctx 2048 --seed 41 --run
```

Change `--seed` to try different codes. Omitting it selects a new seed on every invocation. Use the same seed, context limit, reply cap, model and server settings to repeat a fresh test. The tool estimates a row count, measures it and keeps the longest prompt it found within the budget. It can leave some space unused. Check the actual input count in the report.

To test a fixed file, use `--published 2048`, `--published 130560`, `--published 500000` or `--published 1000000`. These numbers identify the prompts by their original Puli lengths. The tool rebuilds the exact bytes and checks the published digest. It refuses to generate if the local count plus the reply cap exceeds the server slot. For example, with SmolLM2 and a 4,096-token slot you can lower the cap to 510.

```sh
python3 -I three-codes.pyz --published 2048 --reply 510
```

Add `--run` only when you want a completion. To stop the server you started, press Ctrl+C in its terminal.

## Read the result

- **Found** means a target code appears as a six-digit number anywhere in the final text. Extra guesses can produce hits.
- **Exact** means only the three codes appear, in order, ignoring whitespace. A correct answer with surrounding prose fails this check.
- **Length** means generation reached its limit. Check `final_answer` before interpreting a miss. Some models use the whole budget on reasoning.
- **Seconds** covers the HTTP completion request. The server already has its model loaded. Puli’s [separate CUDA test](long.md) includes process startup and loading.

The local tool queries `/props` and `/v1/chat/completions/input_tokens` on `127.0.0.1`. Change the port with `--port`. It ignores HTTP proxies and rejects redirects. The optional `--run` sends one request to `/v1/chat/completions` at temperature zero with `reasoning_effort` set to `low`. The chat template determines how it treats that setting. Only `message.content` counts. A mismatch between the preflight count and reported prompt usage stops scoring. The tool never retries a completion. A socket timeout can leave the server working on the previous request.

The JSON output omits model paths, prompt text, reasoning and answers. A seed can regenerate the synthetic codes. No private documents are needed.

## Where the counts come from

For each of six Q4_K_M files we started llama.cpp b13638 on a Linux CPU with a 4,096-token slot and ran `--compare --json`. Only the counter processed the four fixed lists. Puli’s row uses its original packed CUDA runner with the low-effort template. Template tokens count toward all seven totals. In [counts.csv](counts.csv), `file_sha256` identifies the listed GGUF or Puli’s `chat.py`. Use the source and revision columns to identify the full checkpoint.

From this directory, rebuild the tool with `python3 -I pack_local.py three-codes.pyz` in a clean checkout. The command refuses to overwrite an existing file.

Powered by Loyal Puli 1.5 by [Loyal](https://loyal.ai) for the packed model measurements.
