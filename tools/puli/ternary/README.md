# Run Loyal Puli 1.5 TQ1_G on a Linux CPU

**Powered by Loyal Puli 1.5 by [Loyal](https://loyal.ai).** Use Loyal’s **7.60 GB** GGUF with a prebuilt copy of llama.cpp that understands the TQ1_G format. The [Linux kit](https://github.com/paul-cch/which-gguf/releases/tag/puli-tq1g-v1.0.0) is 9.8 MB. It includes a chat program, a local API and 63 memory estimates. It leaves your system’s llama.cpp alone.

[Open the CPU notebook](https://colab.research.google.com/github/paul-cch/which-gguf/blob/puli-tq1g-v1.0.0/tools/puli/ternary/quickstart.ipynb) · [Check RAM before downloading](https://paul-cch.github.io/which-gguf/loyal-puli-1-5/#layout=TQ1_G&run=plan) · [Download the notebook](https://github.com/paul-cch/which-gguf/releases/download/puli-tq1g-v1.0.0/quickstart.ipynb)

Use x86-64 Linux with AVX2, FMA, F16C, SSE4.2, Bash, GNU core utilities, glibc 2.34+, libstdc++ with GLIBCXX_3.4.30, GNU OpenMP and Python 3.10 or later. A 2,048-token chat slot with F16 cache needs an estimated **7.22 GiB** for the model and buffers. Leave extra RAM for the process, OS and other apps. Allow 10 GB of free disk for the full setup.

This model is for adults. Review [Loyal’s license](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B-GGUF/blob/1942c4667ec1ac4ba2c64513739f3b99390ab983/LICENSE-NAL.txt), [base license](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B-GGUF/blob/1942c4667ec1ac4ba2c64513739f3b99390ab983/LICENSE) and [usage policy](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B-GGUF/blob/1942c4667ec1ac4ba2c64513739f3b99390ab983/USAGE_POLICY.md) first. Keep the credit visible. Section 11 restricts integration with Anthropic products and use of the weights and outputs.

With a 4K slot, the server peaked at **7.55 GiB**. The median short reply took 104 seconds on four virtual CPU threads. [See the ten requests](#cpu-results).

## Check the runtime first

In a new private directory, download the [installer](setup_puli.py) and verify it. This step starts the CPU runtime and prints the memory plan. It skips the model download.

```bash
curl -fLsS --proto =https --proto-redir =https -o setup_puli.py \
  https://github.com/paul-cch/which-gguf/releases/download/puli-tq1g-v1.0.0/setup_puli.py &&
echo '4dc6f299d7855f8532ebed4cfb6fe5bdc4f438632d5b4d42647dc4aab8b4c264  setup_puli.py' | sha256sum --check - &&
python3 -I setup_puli.py
```

Look for `7.22 GiB` and `Ready`. If a library is missing, install the matching system package or [build from source](#build-from-source). To try another setting without any network request, run `CTX=32768 KV=q8_0:q4_0 ./Puli/puli-tq1g-linux-avx2/puli --plan`.

## Verify the weights and ask a question

If you **already have the TQ1_G GGUF**, replace the path below. The installer reads and verifies the entire file in place. It leaves the original unchanged.

```bash
export MODEL='/path/to/Loyal-Puli-1.5-30B-TQ1_G.gguf'
python3 -I setup_puli.py --existing "$MODEL"
```

If you **need the model**, use this instead. It downloads [one pinned file from Loyal](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B-GGUF/blob/1942c4667ec1ac4ba2c64513739f3b99390ab983/Loyal-Puli-1.5-30B-TQ1_G.gguf). After an interruption, repeat the same command in the same directory to resume. A file with the wrong checksum stays separate. Check the revision and start in a fresh directory if necessary.

```bash
python3 -I setup_puli.py --weights
export MODEL="$PWD/Puli/Loyal-Puli-1.5-30B-TQ1_G.gguf"
```

Once you see `Verified the model`, stay in the same terminal and run the following command.

```bash
LIMIT=256 ./Puli/puli-tq1g-linux-avx2/puli 'What is the capital of Australia? One word.'
```

Drop the question to chat. In a new terminal, set `MODEL` again. The launcher checks the bundle and the GGUF header on each start. Use `--verify` to recheck the full file. [How to serve the local API, try nine requests and run the three-code test](USAGE.md#use-a-local-api)

Already have the 6.98 GB packed checkpoint? You can [run that folder directly](../../../puli-cpu/) without fetching a GGUF. For a standard GGUF, [choose one of the other five builds](../#puli-15).

## CPU results

The server answered all eight short questions correctly, streamed the same answer to the addition question and returned the three codes in order. **Peak server RAM was 7.55 GiB.** The median short request took **104 seconds**. The longest test took **15 min 27 s**. I’d leave at least a few GiB of RAM free above the estimate and try a short prompt first.

| Question | Input tokens | Generated tokens | Seconds | Result |
| --- | ---: | ---: | ---: | --- |
| Add 17 and 25 | 166 | 31 | 89.7 | Match |
| Copy a four-character code | 166 | 72 | 118.0 | Match |
| Name Japan’s capital | 162 | 39 | 93.7 | Match |
| Write 7 in Spanish | 167 | 52 | 104.7 | Match |
| Count apples in four boxes | 174 | 55 | 109.6 | Match |
| Extract a JSON field | 176 | 64 | 115.7 | Match |
| Name a color from its hex code | 167 | 46 | 100.8 | Match |
| Sort three numbers | 170 | 47 | 102.4 | Match |
| Add 17 and 25 (stream) | 166 | 31 | 89.6 | Match |
| Find three codes in 185 records | 2,048 | 86 | 926.8 | Exact, in order |

I ran the [Linux kit](https://github.com/paul-cch/which-gguf/releases/tag/puli-tq1g-v1.0.0) on four virtual CPU threads with `CTX=4096 KV=f16 THREADS=4 ./puli --server`. I sent each request once on the same server. Times start after the server loaded and include reasoning. The short questions used low effort, greedy decoding, no prompt reuse and a 256-token limit. The [three-code lookup](https://paul-cch.github.io/which-gguf/recall/) allowed 512 tokens. All ten requests stopped before the limit. The median covers only the first eight.

The [4K plan](memory.csv) budgets 7.25 GiB for model and buffers. Linux reported 7.40 GiB peak resident memory after the nine short requests and 7.55 GiB after the lookup. These are server process high-water marks from `/proc`. They exclude the client and other programs. Results depend on the machine, prompt and runtime.

I also ran all three notebook code cells locally with the verified kit and GGUF already on disk. The last line of the answer named Canberra. I haven’t tested hosted Colab, a Mac or a GPU with this kit. These are setup checks on short examples. They tell us little about long conversations or general quality.

[Measurements, file hashes and token counts](../../../data/puli-1.5-tq1g.json) · [Run the same checks](USAGE.md#check-the-server-with-nine-requests) · [See the separate 1M result for the packed CUDA runner](https://paul-cch.github.io/which-gguf/recall/)

## Build from source

Use a fresh directory on x86-64 Linux. Install Git, a C++17 compiler with OpenMP, CMake, Ninja, GNU binutils and Python 3.10+. Start at the root of [this source release](https://github.com/paul-cch/which-gguf/tree/puli-tq1g-v1.0.0).

```bash
kit=tools/puli/ternary
JOBS=2 bash "$kit/build.sh" puli-build
python3 -IB "$kit/bundle.py" puli-build puli-local.tar.gz
mkdir puli-local && tar -xzf puli-local.tar.gz -C puli-local
./puli-local/puli-tq1g-linux-avx2/puli --version
./puli-local/puli-tq1g-linux-avx2/puli --plan
```

The build pins [llama.cpp b13449](https://github.com/ggml-org/llama.cpp/tree/0e66caddc718cfabf35b7c04c4097a8cfa26eb4e), checks [Loyal’s patch](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B-GGUF/blob/1942c4667ec1ac4ba2c64513739f3b99390ab983/llama.cpp-puli-tq1g.patch) and license files by SHA-256, applies the patch, adds model credit to the four tools and API response header, then runs the upstream quantization tests. [Changes and licenses](NOTICE.txt)

To build offline, set `LLAMA_MIRROR` to a local clone containing the b13449 tag and `LOYAL_INPUTS` to a directory with the patch, README and three license and policy files listed in [prepare.py](prepare.py). The archived runtime uses CPU only. Two clean builds here produced identical archives with GCC 11.4.0, CMake 4.5.1, Ninja 1.13.2 and Python 3.12.13. Other toolchains may produce different bytes.

## Reproduce the 63 memory plans

From the same source root, use the patched build above. The planner requests a 13,175,360-byte header and creates a temporary sparse file. Use a filesystem that supports sparse files. If you have the original GGUF, add `--local "$MODEL"` to the Python command to stay offline.

```bash
src="$PWD/puli-build/llama"
bin="$PWD/puli-build/build/bin"
c++ -std=c++17 -O2 -I"$src/include" -I"$src/src" -I"$src/ggml/include" \
  tools/planner.cpp -L"$bin" -Wl,-rpath,'$ORIGIN' -lllama -lggml-base -o "$bin/planner"
python3 -IB tools/puli/ternary/plans.py --planner "$bin/planner" \
  --fit "$bin/llama-fit-params" --out puli-plans.csv
diff -u tools/puli/ternary/memory.csv puli-plans.csv
```

[memory.csv](memory.csv) covers seven context sizes from 2,048 to 131,072 positions and nine combinations of F16, Q8_0 and Q4_0 keys and values. The chat estimate budgets for one slot with Flash Attention, 512 batch tokens, 128 microbatch tokens and repacking off. The separate `llama-fit-params` estimate reserves more output rows. The script compares the model, cache and compute columns against the tool at its displayed MiB precision. Both estimates exclude some process overhead. They give no evidence of quality at long context.
