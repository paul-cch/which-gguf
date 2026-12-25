# Reproduce the software Vulkan comparison

Powered by Neutrino, Fermion Research

This experiment asks whether Mesa’s CPU implementation of the Vulkan operations agrees with the CPU reference for Neutrino-2 by Fermion Research. It does **not** test a graphics card. The downloadable kit always uses the port’s normal acceleration check.

## Check the regular build

Use a separate [source build](README.md#build-from-source) with the destination `comparison`. Set `VK_ICD_FILENAMES` to the path to your Mesa lavapipe ICD manifest. Use an isolated build directory with no other llama.cpp libraries on your search path. The device listing should show just one CPU device, `llvmpipe`.

```sh
export GGML_VK_VISIBLE_DEVICES=0 LP_NUM_THREADS=1
export GGML_VK_DISABLE_COOPMAT=1 GGML_VK_DISABLE_COOPMAT2=1
export OMP_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
bin=comparison/build/bin
"$bin/llama-cli" --list-devices
"$bin/test-backend-ops" test -b Vulkan0 -o 'MUL_MAT_ID_TB,INKLING2_.*' \
  --output csv -j 1 > regular.csv 2> regular.log
```

I used LLVM 15.0.7 with Mesa’s CPU driver. Its feature query returned true for `shaderIntegerDotProduct`. The signed and mixed-sign 4×8-bit acceleration flags were both false. In the regular build, 32 packed expert and 108 normal-float comparisons reported `not supported`.

## Test software arithmetic separately

I kept the support checks and source of every shader intact. For the second test, I compiled just the Vulkan backend translation unit with the edit below, linked a separate copy of the library, then selected that copy for the test executable. The regular library and launcher stayed unchanged.

To reproduce that test in the disposable `comparison` tree, open `comparison/llama/ggml/src/ggml-vulkan/ggml-vulkan.cpp`. At the pinned revision line 5233 applies the acceleration requirement.

```cpp
device->integer_dot_product = device->integer_dot_product && (device->integer_dot_signed || device->integer_dot_mixed);
```

For this test only, replace that line with the following guard. It rejects physical GPUs, missing features and accelerated devices. Neither acceleration flag changes.

```cpp
vk::PhysicalDeviceShaderIntegerDotProductFeaturesKHR qa_dot;
vk::PhysicalDeviceFeatures2 qa_features;
qa_features.pNext = &qa_dot;
device->physical_device.getFeatures2(&qa_features);
if (device->properties.deviceType != vk::PhysicalDeviceType::eCpu ||
    !device->integer_dot_product || !qa_dot.shaderIntegerDotProduct ||
    device->integer_dot_signed || device->integer_dot_mixed) {
    throw std::runtime_error("Wrong device for software Vulkan QA");
}
std::cerr << "QA ONLY: nonaccelerated integer-dot feature enabled on CPU device" << std::endl;
```

Rebuild the test target only. Keep this experiment out of the package and don’t use its timings to estimate GPU performance.

```sh
cmake --build comparison/build --parallel 1 --target test-backend-ops
"$bin/test-backend-ops" test -b Vulkan0 -o 'MUL_MAT_ID_TB,INKLING2_.*' \
  --output csv -j 1 > software.csv 2> software.log
grep -F 'QA ONLY:' software.log
```

Check both CSVs from the project directory `tools/neutrino/vulkan`. The parser checks the device, count and uniqueness of the test cases. The CSV contains a separate `supported` column. The process exit code by itself can miss unsupported cases.

```sh
python3 -B - <<'PY'
import collections
from pathlib import Path
import run

for file in ("regular.csv", "software.csv"):
    cases = run.report(Path(file).read_text(), "Vulkan0")
    counts = collections.Counter()
    for row in cases.values():
        counts.update(row)
    print(file, dict(counts))
PY
```

[All 392 comparisons](../../../data/neutrino-2/packed/vulkan-cases.csv) passed in the separate software experiment.

## Why the tester changed

The AVX2 path reconstructs pairs from independent centroids. A synthetic table can instead store arbitrary pairs. The CPU implementation now checks whether a table factors into those centroids and uses the general scalar lookup if it doesn’t. I retained the original 54 arbitrary-pair cases and added 54 cases with synthetic independent centroids. Both paths are exercised.

The packed expert test also compared guard tensors before initializing their values. Some contained NaNs. I initialized the guards on both sides, kept the guard checks and comparison thresholds, and sent diagnostics to standard error to keep the CSV readable. [The patch](backend.patch) contains the full changes.

## Repeat the CPU copy check

The Vulkan kit also has a CPU mode. Its answer to one copy request differed from the earlier CPU kit. The two kits include different sets of upstream optimizations. This test checks whether the extra AVX2 code affects the answer **within the twelve-patch port**.

Generate `full.txt` with the [existing test input instructions](../packed/README.md#repeat-the-cpu-comparison). Set `PROMPTS` to the absolute path of that file and `MODEL` to the absolute path of the verified Trellis GGUF. Use a fresh standard build of the Vulkan package named `paired`. Keep the software experiment above separate. Run the following in `tools/neutrino/vulkan`.

```sh
bin="$PWD/paired/build/bin"
port="$PWD/paired/llama"
sed '/^    mp.n_gpu_layers = 0;$/a\    ggml_backend_dev_t none[] = {nullptr};\n    mp.devices = none;' \
  ../packed/profile.cpp > paired/profile.cpp
c++ -O2 -Wall -Wextra -std=c++17 -I"$port/include" -I"$port/ggml/include" \
  paired/profile.cpp -L"$bin" -Wl,-rpath,'$ORIGIN' -lllama -o "$bin/profile"
python3 -IB ../packed/repeat_copy.py "$bin/profile" "$MODEL" "$PROMPTS" 12 paired/avx.json
```

Now restore just the upstream CPU operations in the disposable build and run the same probe. I rebuilt this translation unit and linked a second library so I could keep both versions. The commands below rebuild it in place in the separate `paired` directory.

```sh
ops=ggml/src/ggml-cpu/ops.cpp
git -C "$port" apply --reverse --include="$ops" "$PWD/backend.patch"
git -C "$port" apply --reverse --include="$ops" "$PWD/../packed/avx2.patch"
echo "864c4f42bef13dc9b9a962044a0293fcefb1a455ff3c59f194f55f23a8a5c6ab  $port/$ops" | sha256sum -c -
cmake --build paired/build --parallel 1 --target ggml-cpu
python3 -IB ../packed/repeat_copy.py "$bin/profile" "$MODEL" "$PROMPTS" 12 paired/original.json
python3 -IB - <<'PY'
import json
from pathlib import Path

def steps(name):
    result = json.loads(Path("paired", name + ".json").read_bytes())
    rows = result["cases"][0]["predictions"]
    return [(x["greedy"], x["stop"], x["logits_sha256"]) for x in rows]

fast = steps("avx")
assert fast and fast == steps("original")
print(len(fast), "steps matched")
PY
```

The input has 48 tokens. The probe clears the context, forces CPU execution, uses two threads and a 2K F16 cache, and takes the highest-scoring token at each step. Each SHA-256 digest covers 200,058 float32 scores for a single step. The [test record](../../../data/neutrino-2/packed/vulkan-checks.json) includes the digests and token IDs under `copy_reference`.
