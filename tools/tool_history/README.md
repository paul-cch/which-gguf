# Why did null come back as “None”?

We gave Qwen3.5-0.8B a chat history with a saved tool call and asked it to call the same function again. In two cases, a field that contained JSON `null` came back as the string `"None"`. Changing one line of the Jinja template fixed both cases.

[Check your file](https://paul-cch.github.io/which-gguf/tool-calls/) · [Open the Dory example](https://paul-cch.github.io/which-gguf/tool-calls/#model=dory&case=null) · [Get the offline kit](https://github.com/paul-cch/which-gguf/releases/tag/tool-calls-v1.0.0)

If the arguments stayed the same and your agent keeps calling the tool, [check your saved history](https://paul-cch.github.io/which-gguf/tool-calls/loops/) or [pause repeated calls in Pi](https://paul-cch.github.io/which-gguf/tool-calls/loops/#guard).

## Try it locally

1. Open a GGUF first shard or the `.jinja` file you pass to llama.cpp. Publishers sometimes change the template when they convert a model. Use your actual file.
2. Pick a square to see the JSON, the rendered text and the arguments the parser recovered. **Try a value** lets you test a sample in your browser. The checker reads at most 24 MiB from a GGUF. It never uploads your file, generates an answer or executes a tool.
3. If a separate template is available, save it next to the model. Add the two flags shown on the page to your existing server command. Replace any previous template override. Restart the server. Remove the flags to go back.

The [single HTML file](https://github.com/paul-cch/which-gguf/releases/download/tool-calls-v1.0.0/tool-calls.html) works offline. You need a browser with WebAssembly SIMD and exception support, Web Crypto and gzip decompression. We tested Chromium and WebKit on Linux.

### From the terminal

Download [check-tools.cjs](https://github.com/paul-cch/which-gguf/releases/download/tool-calls-v1.0.0/check-tools.cjs) and compare its SHA-256 with [the release checksums](https://github.com/paul-cch/which-gguf/releases/download/tool-calls-v1.0.0/SHA256SUMS). Use Node 20 or newer. No packages to install.

```sh
node check-tools.cjs --example
node check-tools.cjs model.gguf --value null --nullable
node check-tools.cjs model.gguf --save override.jinja
llama-server -m model.gguf --jinja --chat-template-file ./override.jinja
```

Use your own model path and compatible server build. The last two commands apply only if the checker offers an override. The CLI writes a new file and refuses to overwrite an existing one. Run `node check-tools.cjs override.jinja --json` to check the export. For Dory use the [recommended fork and its flags](https://huggingface.co/paulccg/Nemotron-Dory2.0-4B-Last-Loop-GGUF#run-it-on-a-linux-cpu).

The checker matches the complete template by SHA-256. It reads `tokenizer.chat_template` from a little-endian GGUF v3 file and gives a nonempty `tokenizer.chat_template.tool_use` precedence. A match verifies only the template. Other metadata and the weights still need their own checks. Even a newline change can give an unknown hash. The checker stops there.

### Check the running server

An existing template override or another application can change what reaches the model. The [Python probe](https://github.com/paul-cch/which-gguf/releases/download/tool-calls-v1.0.0/probe.py) sends synthetic fixtures to llama-server on this computer. Use Python 3.10 or later. It has no third-party dependencies.

```sh
python3 -I probe.py --port 8080 --case null
python3 -I probe.py --port 8080 --case true
python3 -I probe.py --port 8080 > rendered.jsonl
```

Check `rendered`. In the first example, the value between the parameter tags should be `null`. In the second it should be `true`. [The server’s /apply-template endpoint](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/tools/server/README.md#post-apply-template-apply-chat-template-to-a-conversation) only formats the prompt. The probe never runs a tool.

## Model test

We ran [Unsloth’s Qwen3.5-0.8B](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/tree/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0) on a Linux x86-64 CPU. Each request ended with “Call preview again with exactly the same arguments as before. Do not write a message.” All 88 replies contained one `preview` call.

| Weights | Original | Override | Changed from wrong to right |
| --- | ---: | ---: | --- |
| Q3_K_M | 19/22 | 21/22 | `null` and `combined` |
| Q4_K_M | 19/22 | 21/22 | `null` and `combined` |

Both files gave the same arguments on every test. They share the same model, template and inputs. Treat these as paired checks. We tried six of the Q4 cases first, completed the other sixteen and then ran all 22 with Q3. The two Q4 batches used fresh server processes. Each case ran once per setting.

**One ambiguity remains.** The field in `nullable-text-null` allows either a string or null. Both versions returned JSON `null` when we supplied the literal string `"null"`. If you need that word, use a string-only field. Consider omitting an optional field to represent absence. Test your own schema.

[Inspect all 88 replies](https://github.com/paul-cch/which-gguf/releases/download/tool-calls-v1.0.0/echo.csv) · [Inputs](cases.json) · [Server settings, prompt hashes and outputs](servers.json)

To repeat the test, choose one of the pinned files, set `model` to its local path and start the [b13638 server](https://github.com/ggml-org/llama.cpp/releases/tag/b13638). We used local Unix sockets. This example uses loopback instead.

```sh
model=Qwen3.5-0.8B-Q4_K_M.gguf
llama-server -m "$model" --host 127.0.0.1 --port 8080 --alias test \
  --offline --no-webui --no-warmup --no-context-shift --no-repack --fit off \
  --load-mode mmap -ngl 0 -fa on -t 1 -tb 1 -c 2048 -b 128 -ub 128 \
  --parallel 1 --cache-ram 0 -ctk f16 -ctv f16 --threads-http 1 --jinja
```

In another terminal, pass `--generate` to send 22 chat requests to the loaded model. This uses greedy decoding, seed 108, thinking off, no prompt caching and up to 260 tokens per reply. For a single case, add `--case null`.

```sh
python3 -I probe.py --port 8080 --model test --generate > original.jsonl
```

Stop the server. Export `override.jinja` from the same GGUF. Start the server again with `--chat-template-file ./override.jinja` after `--jinja`. Repeat the probe with another output filename. The probe’s `exact` flag compares the parsed JSON values, including their types. Whitespace between JSON tokens and object key order do not affect the result.

## Text replay

The checker asks a narrower question. If a model returned the exact call text shown in its history, would llama.cpp parse it back into the same arguments?

For each case, [the bridge](history.cpp) calls `common_chat_templates_apply`, extracts the last complete `<tool_call>` block and passes it to the [complete text parser](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/common/chat.cpp#L1983-L2010). The parser prepends the generation prompt. **No call** means the parser returned no tool call for that text. A model can generate something different. Both Qwen files repeated the booleans correctly even when text replay failed.

| Default template in the sample | GGUF listings | Preserved on replay | With override |
| --- | ---: | ---: | ---: |
| Converts primitive values to text | 201 | 16/22 | 21/22 |
| Also writes Python-style lists and objects | 2 | 14/22 | 21/22 |
| Already writes non-string values as JSON | 10 | 21/22 | No change offered |

The two outliers were the Q4_K_M conversions of Qwen3-Coder-30B-A3B-Instruct from Unsloth and LM Studio. The [original Qwen template](https://paul-cch.github.io/which-gguf/tool-calls/#model=s8&case=nested) preserved nested values. [This Unsloth template](https://paul-cch.github.io/which-gguf/tool-calls/#model=coder&case=nested) did not.

The [source list](sources.csv) covers 213 GGUF listings across 58 repositories, 20 upstream model repositories and four llama.cpp examples. The GGUF sample includes all 57 Dory and 127 Cascade listings in our earlier studies. It also includes one selected build from each of 29 other repositories. We chose the XML-style tool format with `<function=` and `<parameter=` markers. We excluded one Bolt E4B template with a different format. The sample overrepresents two model families. It cannot estimate a failure rate across the Hub.

The 213 listings have 205 distinct first-file digests. For split files we sampled only the first part. In `sources.csv`, the publisher’s full file digest and our sample digest are separate. `sample_start` is inclusive and `metadata_end` is exclusive. For the Dory and Cascade groups we used saved headers. For the other files we inspected the last 256 KiB of the header using known offsets. `offset` and `length` locate the template in the source file.

All 237 sources reduce to 26 distinct templates. We tested those 26 and 18 one-line overrides in [llama.cpp b13638](https://github.com/ggml-org/llama.cpp/tree/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4). Each got 22 cases with thinking off and on. We repeated the Dory pair on [shan18’s fork](https://github.com/shan18/llama.cpp/tree/c7a2009584dce855eb7dece379010e89f1ceb521). All **2,024** native outputs matched the WebAssembly build byte for byte. The two thinking modes had the same call outcomes.

We checked the rendered calls separately with `/apply-template`. The Dory CPU kit used the Last Loop header with a sparse zero-filled weight area. We used the real Qwen weights for both quantizations. The 264 calls matched the bridge. Only the Qwen echo test generated responses.

## Rebuild and verify

Run these commands from the repository root. `report.py` checks the recorded outputs and recreates the browser data and CSV. Add `--parquet` with PyArrow installed to regenerate [the Hub table](https://huggingface.co/datasets/paulccg/which-gguf/viewer/tool_history/test). The release also includes [the same data as CSV](https://github.com/paul-cch/which-gguf/releases/download/tool-calls-v1.0.0/tool_history.csv).

```sh
python3 -I tools/tool_history/report.py results
cmp results/data.js docs/tool-calls/data.js
python3 -I tools/tool_history/bundle.py standalone
node --test tests/tool-calls.test.js
node standalone/check-tools.cjs --example
```

For native replay, set `LLAMA` to a clean b13638 checkout and `LIBS` to its matching Linux shared libraries. The bridge reads synthetic JSON lines. Only pass trusted templates. `native.py` checks the template hash before launching it. For the Dory fork, use its matching checkout and libraries, provide the original Dory Jinja file and add `--runtime dory` to the Python command.

```sh
bash tools/tool_history/build-native.sh "$LLAMA" "$LIBS" ./native-replay
LD_LIBRARY_PATH="$LIBS" python3 -B tools/tool_history/native.py ./native-replay tools/tool_history/example.jinja
```

For the single-threaded WebAssembly engine, use Emscripten 7.0.5, CMake and Ninja. The worker uses the same llama.cpp renderer and parser. The bridge disables the threaded logger for this build. No tokenizer, model file or GPU is required.

```sh
bash tools/tool_history/build.sh "$LLAMA" ./wasm-build
sha256sum ./wasm-build/web/engine.wasm docs/tool-calls/engine.wasm
```

## Credits

The Dory override matches [mr-andrey-isachenko’s proposal](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/discussions/2) at revision `c1fd359704d5577cf7206db615b81c9ee93f9020`. It preserves strings and formats other values as JSON. The checker also handles the Step template’s `ensure_ascii=False` option and the two different Qwen3-Coder templates. See [the three exact edits](changes.json).

The bundled example is the [Qwen3.5-4B chat template](https://huggingface.co/Qwen/Qwen3.5-4B/blob/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/chat_template.jinja), copyright 2026 Alibaba Cloud, Apache 2.0. Each local template retains its publisher’s terms. [Notices](../../docs/tool-calls/notices.txt) · [llama.cpp and Emscripten licenses](../../docs/kv-lab/engine-licenses.txt)
