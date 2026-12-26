# Stop repeated tool calls in Pi

If an agent runs the same command after every build error, you can stop the next call before it runs. The [Pi extension](https://github.com/paul-cch/which-gguf/releases/download/tool-loops-v1.0.0/stop-repeats.js) allows three consecutive turns with the same tools and arguments. It blocks the fourth and asks you to review the results. It leaves the reasoning history alone.

[Check a session locally](https://paul-cch.github.io/which-gguf/tool-calls/loops/) · [Get the offline HTML](https://github.com/paul-cch/which-gguf/releases/download/tool-loops-v1.0.0/tool-loops.html) · [Download all tools and checksums](https://github.com/paul-cch/which-gguf/releases/tag/tool-loops-v1.0.0)

## Try it for one session

Read [stop-repeats.js](stop-repeats.js) before loading it. Extensions run with your permissions. This one has no imports. It reads Pi’s current branch at the `tool_call` event. It does not open files, make network requests or change your settings.

```sh
pi -e ./stop-repeats.js
```

After a pause, inspect the last result and give the agent a new instruction. That resets the count. If the task involves deliberate polling, allow more calls with `pi -e ./stop-repeats.js --tool-repeat-limit 10`. Pick an integer from 1 to 99. Omit the extension to run normally.

We tested [Pi 1.10.0](https://www.npmjs.com/package/@earendil-works/pi-coding-agent/v/1.10.0) on Linux with Node 24.19.0. Pi lets a [tool call handler](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/extensions.md#tool-call-events) block a call before execution. The agent stops early when every result in the batch terminates. Check how your version and other extensions handle termination. The check applies to top-level proposals, before any changes other extensions make to tool inputs.

**Keep your normal permission checks.** A repeat limit still lets the first calls run. It cannot catch changing arguments, shuffled calls, alternating actions, nested tool dispatches or work repeated inside a single command. A blocked or invalid sibling can change whether Pi ends the turn. If this extension cannot compare a proposed batch, it requests a pause.

## Inspect a saved run

Choose a saved Pi v3 session file or one Chat Completions history. You can also use [check-turns.mjs](https://github.com/paul-cch/which-gguf/releases/download/tool-loops-v1.0.0/check-turns.mjs) with Node 22.12 or later. Each release script works on its own.

```sh
node check-turns.mjs --example
node check-turns.mjs session.jsonl > counts.json
node check-turns.mjs --limit 5 history.json
```

1. **Pi** reads the original proposals on the branch that ends at the last saved entry. Use the session JSONL file. The event stream from `--mode json` has a different format. Positions are file line numbers starting at one. A compaction entry keeps the count. Context rewrites and summaries can change what the model saw.
2. **Chat Completions** accepts an object with `messages` or the array itself. Each assistant `tool_calls` entry needs `type: "function"`, a name and a JSON object or a string encoding that object. Positions start at message one and include tool results.
3. **A match** requires the full ordered batch of tools and arguments. The comparison ignores object key order, call IDs, results and reasoning. String contents, JSON types and array order matter. A new user instruction, an assistant reply without calls or a changed batch ends a run.
4. **Read the counts**. `count` includes the first matching turn. `width` counts calls per turn. `pauseAt` is the first position over the limit, or null. It marks a proposal, which might already have been blocked. `identicalNotes` compares consecutive nonempty reasoning fields in a run. Missing fields are excluded from `comparableNotes`.

The checker accepts UTF-8 files up to 32 MiB. It rejects duplicate JSON keys, malformed arguments, deep nesting and unsafe integer arguments. Numbers use JavaScript precision. The browser reads the file in a local worker. Its report contains only counts, positions and the format. No tool names, arguments, file names, session IDs, reasoning or output text are included. Review counts before sharing them.

The [Neutrino 2 report](https://huggingface.co/FermionResearch/Neutrino-2/discussions/18) describes runs of 164 and 15 identical calls. Our example borrows those two lengths. We used invented lookups and changing results. We did not have the session. Another [NemoChonk report](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/discussions/68) describes repeated reasoning even on turns where the actions differed. That is why the check uses the actions.

## Other Chat Completions clients

Download [turns.mjs](https://github.com/paul-cch/which-gguf/releases/download/tool-loops-v1.0.0/turns.mjs) next to your Node program. Pass the messages already sent and the fully assembled assistant response separately. For streamed responses, wait until the arguments are complete.

```js
import { pauseNext } from "./turns.mjs";

function reviewNeeded(messages, proposal) {
  try {
    return pauseNext(messages, proposal, 3);
  } catch {
    return true;
  }
}
```

If this returns true, stop before dispatching any tool and ask the user to review the result. A false result says only that the batch passed this repetition check.

## Pi test

Place [check_pi.py](check_pi.py) next to [stop-repeats.js](stop-repeats.js). Run `python3 -I check_pi.py` with Python 3.10+ and Pi on your path. The test starts a temporary server on loopback. It uses a fresh agent directory, scripted Chat Completions responses and the built-in `read` tool. It changes the contents of the temporary files on each turn. No model or account is needed.

| Scripted request | Reads completed | Calls blocked |
| --- | ---: | ---: |
| Six reads without the extension | 6 | 0 |
| Same six reads with the default limit | 3 | 1 |
| Read two files in the same order each turn | 6 | 2 |
| Read one file three times, then repeat with another | 6 | 1 |
| Alternate between files for six turns | 6 | 0 |
| Repeat one read with a limit of one | 1 | 1 |

The provider received no further requests after each block. A seventh check used `--no-session --print`. It received four requests and printed one pause notice. We tested the guard with a scripted provider. We have no estimate for how often a model would loop.

## Template test

**Turning off new reasoning can still leave earlier reasoning in the prompt.** The [Neutrino 2](https://paul-cch.github.io/which-gguf/tool-calls/loops/#template=neutrino) and [Unsloth NemoChonk](https://paul-cch.github.io/which-gguf/tool-calls/loops/#template=nemo) templates kept all three labels with the defaults, `--reasoning off` and `--no-reasoning-preserve` on llama.cpp b13638.

We put one marker in an earlier answer and one in each of two subsequent tool calls. Each cell below shows the number still present after the second tool result, then after a new user message. The client sent all three `reasoning_content` fields.

| Templates | Default | `--reasoning off` | `--no-reasoning-preserve` |
| --- | --- | --- | --- |
| Neutrino 2, NemoChonk in Unsloth and llama.cpp, Glimmer 1.5, Inkling 2 Small, MiniMax M3 | 3 → 3 | 3 → 3 | 3 → 3 |
| Qwen4, Qwen3.8, Nemotron Nano, Dory, Cascade, GLM 4.7 Flash | 3 → 3 | 3 → 3 | 2 → 0 |
| DeepSeek V4 Flash 0731 | 3 → 3 | 0 → 0 | 3 → 3 |
| Qwen3, Qwen3.5, Step 3.5 Flash, Gemma 4, GPT OSS | 2 → 0 | 2 → 0 | 2 → 0 |
| Qwen2.5, Qwen3 Coder | 0 → 0 | 0 → 0 | 0 → 0 |

When we omitted only the last marker, the previous markers behaved the same. Omitting all three removed all markers. Every prompt still contained both argument tags and both tool result tags. A retained marker says only what text the template included. We did not generate responses, test tokenization or measure model quality. Check your model’s guidance before changing what the client sends.

### Check a running server

Download [replay_probe.py](https://github.com/paul-cch/which-gguf/releases/download/tool-loops-v1.0.0/replay_probe.py). Use a llama-server you control on the local machine. The probe sends only fixed messages to [`/apply-template`](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/tools/server/README.md#post-apply-template-apply-chat-template-to-a-conversation) on 127.0.0.1 or a Unix socket. It does not follow redirects, call a tool or request generation.

```sh
python3 -I replay_probe.py --fixtures
python3 -I replay_probe.py --port 8080
python3 -I replay_probe.py --thinking all --port 8080 > default.jsonl
```

The three numbers in `notes` count the earlier answer, first call and second call markers. Restart the same server with `--no-reasoning-preserve` and repeat the last command with a new output file. Try `--reasoning off` separately. The [preservation flag](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/common/jinja/caps.cpp#L24-L29) sets template variables. Each template decides how to use them.

### Scope and provenance

[1,080 prompt checks as CSV](https://github.com/paul-cch/which-gguf/releases/download/tool-loops-v1.0.0/prompt-markers.csv) · [Source revisions, server flags and prompt digests](prompts.json) · [Interactive comparison](https://paul-cch.github.io/which-gguf/tool-calls/loops/#templates)

We ran 20 distinct templates with three server configurations. Each got two conversation endings, three choices of which notes to send, and three choices for the request’s `enable_thinking` parameter (absent, false, true). All checks used Linux CPU servers and local Unix sockets. We picked these examples because they were available locally and covered several ways to format tools. Related templates share code.

1. For Neutrino 2 Q5_0 and Unsloth NemoChonk Nano UD-IQ2_XXS, we used GGUF headers with sparse weight areas. The Neutrino template matches [Fermion’s original](https://huggingface.co/FermionResearch/Neutrino-2/blob/8b242b071c7ff77d34a57c42deb4450d36ce7c27/chat_template.jinja). The Unsloth template digest matches [UD-Q4_K_XL at the same revision](../../data/nemo-prompts.csv).
2. We used full Q4_K_M files for Qwen2.5 0.5B Instruct, Qwen3 0.6B and Qwen3.5 0.8B.
3. We loaded each of the other 15 Jinja files as a separate `--chat-template-file` on SmolLM2 135M Q4_K_M. This checks how a specific file formats these fields. Its usual tokenizer, special tokens, engine and server options can differ.

We compared each server’s `/props` template with the pinned file. The [Jinja lexer](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/common/jinja/lexer.cpp#L43-L60) normalizes line endings and removes one final newline. The [GPT OSS compatibility change](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/common/chat.cpp#L1091-L1100) also affects the served digest. Both digests are recorded. Prompt hashes can vary when a template includes the current date.

From the repository root, run `node --test tests/turns.test.mjs` and `python3 -I tools/turns/bundle.py output`. The second command checks the recorded comparisons and rebuilds the release in a new directory. Use `--write` to update the generated browser script.

Powered by Neutrino, Fermion Research.
