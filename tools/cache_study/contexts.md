# How long a context can I use?

A file can fit at 32K and exceed a RAM budget at 64K. To find the last affordable step between them, ask llama.cpp for the buffer sizes at each context length. The cost of the compute graph can fall as the context grows. A search that stops at the first over-budget reading can miss a later fit.

## What the planner measures

The pinned [llama.cpp context code](https://github.com/ggml-org/llama.cpp/blob/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098/src/llama-context.cpp#L464-L475) rounds a single sequence up to a multiple of 256. Start at 2,048 and advance by 256 to the lower of the declared context and 262,144. Keep the CPU settings from [the original mixed-cache table](mixed.md) with one sequence, two threads, Flash Attention, 512 batch tokens, 128 microbatch tokens and the default sliding window. Include weight buffers, context state and compute buffers. Count repacked weights once.

For example, the [sliding cache](https://github.com/ggml-org/llama.cpp/blob/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098/src/llama-kv-cache-iswa.cpp#L69-L78) includes room for a microbatch. The first 256 tokens above 2,048 on Glimmer cost 13 MiB of F16 context state. The next 256 cost 3.25 MiB. Linear interpolation between 2K and 4K would give the wrong cost for both steps.

The batch planner leaves the library's output limit at its default, which allows up to 512 outputs. A single conversation can use less compute memory. In a separate check, llama-cli b13638 logged a limit of one output for text generation on SmolLM2. Model layouts and the runtime version also matter. Neither estimate includes all memory used by a running process.

## How to reproduce the measurements

Build the [native planner](../build-planner.sh) on Linux. The full pass needs the 4.6 MiB [template archive](../../data/gguf-templates.tar.xz), a temporary filesystem that supports sparse files and several CPU hours. It never requests model weights. Use a fresh directory for the results.

```sh
python3 -m pip install -r tools/requirements.txt
tools/build-planner.sh
python3 tools/cache_study/context_grid.py --out .work/aligned-plans --tmp /dev/shm
python3 tools/cache_study/context_export.py --native .work/aligned-plans --write
python3 -m unittest discover -s tests -p test_context_grid.py
```

The [catalog](../../docs/catalog.json) already groups 2,185 builds into 91 profiles with identical context and compute allocations at the original lengths. The [mixed plans](../../docs/kv-cache/memory.json) use the same groups. The first file in catalog order represents each profile. Run every supported pair and length for that file. Check its original measurements byte for byte. Keep the individual weight and repack sizes for every file.

On each of the other 2,094 builds, check every supported pair at the first and last new length and at one length in each half of the new range. The repository, revision and quantization determine those two choices. Remove duplicate lengths. A model limited to 2,048 tokens gets that single check. Stop if a probe disagrees with its profile. The other lengths on those builds are estimates that reuse the representative's context and compute sizes.

The resulting plan calls for 467,277 measurements on representatives and 73,824 checks across the other builds. The Parquet export keeps those two sets distinct. It contains only direct measurements. The browser index stores the first allocation and runs of equal differences between consecutive allocations. The export decodes them and checks every byte against the planner. A good memory estimate does not establish that a model can use the full context effectively.
