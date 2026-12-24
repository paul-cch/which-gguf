# IQ3_S and Q3_K use the same space. Do they take the same CPU time?

Six active expert matrices took exactly 30,412,800 bytes in either format. In two synthetic tests on one AVX2 thread, IQ3_S took **2.39 to 3.12 times as much process CPU time** as Q3_K. This measures a single matrix operation. We did not run the full DeepSeek model.

[Explore all nine formats](https://paul-cch.github.io/which-gguf/expert-cpu/) · [Get the Linux x86-64 test](https://github.com/paul-cch/which-gguf/releases/download/expert-cpu-v1.0/expert-cpu-linux-x64.tar.gz)

| Process CPU time relative to Q3_K | Gate or up, first run | Gate or up, second run | Down, first run | Down, second run |
| --- | ---: | ---: | ---: | ---: |
| IQ3_S, 30.41 MB | 3.12× | 2.43× | 3.04× | 2.39× |
| IQ3_XXS, 27.10 MB | 1.96× | 1.61× | 1.89× | 1.58× |

Both IQ formats took longer than Q3_K in every paired round for both shapes. The first run was pinned to one logical CPU. In the second, we used the packaged runner on the same shared Linux VM and let Linux choose the CPU. Background load changed too. The difference between runs cannot tell us the effect of pinning.

Raw timings for the [first run](https://paul-cch.github.io/which-gguf/expert-cpu/timings.csv) and [second run](https://paul-cch.github.io/which-gguf/expert-cpu/runner.csv) include all 20,736 calls.

## What is inside a DeepSeek Q3 download?

We counted 120 routed expert tensors in each of three [Unsloth DeepSeek V4.1 Flash 1214 builds](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/d84dcdef7b153330554f89c54070152486b12b8f). Each of the 40 blocks has a gate, up and down tensor with 384 experts and 4,529,848,320 values per tensor.

| File label | IQ formats | Q3_K | MXFP4 |
| --- | ---: | ---: | ---: |
| UD-Q2_K_XL | 113 | 0 | 7 |
| UD-Q3_K_XL | 21 | 8 | 91 |
| UD-Q4_K_XL | 0 | 0 | 120 |

The Q3 build has 11 IQ3_S, six IQ2_S and four IQ3_XXS tensors. The four IQ3_XXS tensors are the gate and up weights in blocks 0 and 39. In the Q4 build all 120 use MXFP4. Shared expert weights, attention and the lookup table are outside these counts.

[Inspect the tensors](https://paul-cch.github.io/which-gguf/gguf-diff/#a=unsloth%2FDeepSeek-V4.1-Flash-1214-GGUF%3AUD-Q3_K_XL&b=unsloth%2FDeepSeek-V4.1-Flash-1214-GGUF%3AUD-Q4_K_XL&group=experts) · [Check the counts from Parquet](https://github.com/paul-cch/which-gguf/blob/main/tools/gguf_diff/README.md#which-deepseek-expert-tensors-use-k-quants)

## Run it on your own CPU

The download includes the benchmark source, a Linux x86-64 executable, two libraries from the [official llama.cpp b13638 CPU release](https://github.com/ggml-org/llama.cpp/releases/tag/b13638), four matching headers and both MIT licenses. You need Bash, glibc, libstdc++, libgomp and a CPU with Haswell-class instructions including AVX2, FMA, F16C and BMI2. The check uses one thread, takes about 255 MiB of RAM on our system and needs no model files or internet access. Check the [release checksums](https://github.com/paul-cch/which-gguf/releases/download/expert-cpu-v1.0/SHA256SUMS) before running downloaded code.

Extract the archive into a fresh directory and run the numerical checks first.

```sh
tar -xzf expert-cpu-linux-x64.tar.gz
cd expert-cpu
bash run-experts.sh --check
bash run-experts.sh --run
```

Open `timings.csv` in the [viewer](https://paul-cch.github.io/which-gguf/expert-cpu/). The file stays in the browser. The [offline viewer](https://github.com/paul-cch/which-gguf/releases/download/expert-cpu-v1.0/expert-cpu.html) works without a network connection. Alternatively, use Python 3.10 or later with the included script.

```sh
python3 expert_summary.py timings.csv validation.txt --write summary.json
```

The script verifies the shapes, encoded byte counts, ordering, balance and all 10,368 timings. A partial CSV fails validation. Use a fresh folder to repeat the run. The program writes no CPU identifiers to the CSV.

## What we measured

The [model configuration](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json) activates six experts per token. We timed one [ggml MUL_MAT_ID](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/tests/test-tiled-mulmat.cpp#L238) call for each synthetic projection, with six active matrices in ordinary CPU storage. Gate and up share a 5,120-element input with 2,304 outputs per expert. Down takes six 2,304-element inputs and produces 5,120 outputs each. Each call processes 70,778,880 stored weight values. There is no repacking.

The table below gives the first run’s medians in milliseconds per call. Each observation averages 16 calls. We kept 36 observations per shape and format in each run. The ratios use the median of the 36 within-round process CPU time ratios to Q3_K. This can differ from dividing the medians in the table. [Switch to the second run in the viewer](https://paul-cch.github.io/which-gguf/expert-cpu/#shape=gate_up&clock=cpu&focus=IQ3_S&reference=Q3_K&sample=runner).

| Format | Gate or up CPU | Down CPU | Gate or up elapsed | Down elapsed | Gate or up ratio | Down ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q2_K | 1.91 | 2.18 | 3.97 | 4.15 | 0.51× | 0.53× |
| Q3_K | 3.61 | 3.85 | 6.04 | 6.62 | 1.00× | 1.00× |
| Q4_K | 2.77 | 2.80 | 4.92 | 5.17 | 0.79× | 0.74× |
| MXFP4 | 4.09 | 4.10 | 6.85 | 6.47 | 1.11× | 1.09× |
| IQ2_XXS | 4.57 | 4.80 | 7.26 | 7.29 | 1.27× | 1.26× |
| IQ2_XS | 6.26 | 6.17 | 8.99 | 9.32 | 1.71× | 1.62× |
| IQ2_S | 5.56 | 5.05 | 8.13 | 7.57 | 1.53× | 1.36× |
| IQ3_XXS | 7.12 | 7.22 | 10.03 | 9.96 | 1.96× | 1.89× |
| IQ3_S | 11.36 | 11.62 | 15.13 | 14.94 | 3.12× | 3.04× |

Both runs used llama.cpp b13638’s Haswell backend. A different processor, backend, thread count or prompt batch can change the ranking. Elapsed time includes waiting for the host to schedule the VM. Process times can also reflect memory contention and imperfect CPU accounting.

In the first run, 64 of 1,152 Q2_K calls registered zero process CPU time. All zero readings remain in the averages. Treat the Q2_K CPU figures with particular caution. One down projection in Q3_K incurred a major page fault. We kept it too. In the second run, all 10,368 process CPU readings were positive and there were no major page faults.

The test uses deterministic synthetic row banks with six active expert slots. Its 3,456 sampled output checks per run compare decoded-weight dot products against the actual backend output. The largest relative RMS error across the 18 cases was below 0.5%. Every timed output matched its warm-up. These checks cover arithmetic on the generated inputs. Routing, inactive experts, other layers, disk reads, end-to-end speed and model quality are outside this experiment.

[Original design](https://github.com/paul-cch/which-gguf/blob/762a62262b1947cf535278af3fa2d68555fd55a3/tools/gguf_diff/expert-protocol.md) · [Timing amendment after two incomplete attempts](https://github.com/paul-cch/which-gguf/blob/880591a9ff17d3f445e594e8a4bed5aebd57ff2e/tools/gguf_diff/expert-protocol.md#timing-amendment-24-december-2026) · [First run summary](https://github.com/paul-cch/which-gguf/blob/main/data/expert-cpu.json) · [Second run summary](https://github.com/paul-cch/which-gguf/blob/main/data/expert-runner.json)

## Build from source

In the extracted directory you can recompile with a C++17 compiler. This builds a separate executable. Verify the bundled files first.

```sh
sha256sum --check SHA256SUMS
c++ -O2 -std=c++17 -Iinclude expert_cpu.cpp -L. -Wl,-rpath,'$ORIGIN' \
    -l:libggml-cpu-haswell.so -l:libggml-base.so.1 -o expert-local
OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 ./expert-local --check
```

To build the archive from a source checkout, use the headers from [llama.cpp commit cbe12fc](https://github.com/ggml-org/llama.cpp/tree/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/ggml/include) and the extracted `llama-b13638-bin-ubuntu-x64.tar.gz`. The [packaging script](https://github.com/paul-cch/which-gguf/blob/main/tools/gguf_diff/expert_pack.py) checks all seven upstream files against pinned SHA-256 values before compiling.

```sh
python3 tools/gguf_diff/expert_pack.py --headers ../llama.cpp/ggml/include \
    --runtime ../llama-b13638 --out expert-cpu-linux-x64.tar.gz
```
