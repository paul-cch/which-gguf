#!/usr/bin/env bash
# Build the dedicated CPU tools for Loyal Puli 1.5 TQ1_G in a new directory.
set -euo pipefail
export LC_ALL=C SOURCE_DATE_EPOCH=1798118400 GIT_TERMINAL_PROMPT=0
umask 022
printf '%s\n' 'Powered by Loyal Puli 1.5 by Loyal (https://loyal.ai)'
if test "$#" -ne 1; then echo 'Usage: bash build.sh NEW_DIRECTORY' >&2; exit 2; fi
if [[ "$(uname -sm)" != 'Linux x86_64' ]]; then echo 'Use Linux x86-64.' >&2; exit 2; fi
for feature in sse4_2 avx avx2 fma f16c; do
 grep -qw "$feature" /proc/cpuinfo || { echo "Missing $feature." >&2; exit 2; }
done
for prog in python3 git cmake ninja c++ sha256sum; do
 command -v "$prog" >/dev/null || { echo "Install $prog first." >&2; exit 2; }
done
jobs="${JOBS:-2}"
[[ "$jobs" =~ ^[1-9][0-9]?$ ]] || { echo 'Set JOBS to an integer from 1 to 99.' >&2; exit 2; }
here="$(cd "$(dirname "$0")" && pwd -P)"
mkdir -- "$1"
dest="$(cd -- "$1" && pwd -P)"
src="$dest/llama"
build="$dest/build"
git -c core.hooksPath=/dev/null -c advice.detachedHead=false clone --no-local \
  --single-branch --no-tags --branch b13449 --depth 1 -- \
  "${LLAMA_MIRROR:-https://github.com/ggml-org/llama.cpp.git}" "$src"
opts=()
if [[ -n "${LOYAL_INPUTS:-}" ]]; then opts+=(--local "$LOYAL_INPUTS"); fi
python3 -IB "$here/prepare.py" "$src" "$dest/upstream" "${opts[@]}"
cmake -G Ninja -S "$src" -B "$build" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS="-ffile-prefix-map=$dest=." -DCMAKE_CXX_FLAGS="-ffile-prefix-map=$dest=." \
  -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON '-DCMAKE_INSTALL_RPATH=$ORIGIN' \
  -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF \
  -DGGML_CPU=ON -DGGML_OPENMP=ON -DGGML_BACKEND_DL=OFF -DGGML_VULKAN=OFF -DGGML_CUDA=OFF \
  -DGGML_SSE42=ON -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=OFF \
  -DGGML_CCACHE=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_SUBPROCESS=OFF \
  -DLLAMA_BUILD_NUMBER=13449 -DLLAMA_BUILD_COMMIT=0e66caddc-puli \
  -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON -DFETCHCONTENT_FULLY_DISCONNECTED=ON
cmake --build "$build" --parallel "$jobs" --target test-quantize-fns
bin="$build/bin"
"$bin/test-quantize-fns" -v | tee "$dest/quant-tests.txt"
grep -Fq 'tq1_g published layout:' "$dest/quant-tests.txt"
grep -Fq 'tq1_g dot product vs reference:' "$dest/quant-tests.txt"
grep -Fxq '0 tests failed' "$dest/quant-tests.txt"
cmake --build "$build" --parallel "$jobs" --target llama-cli llama-server llama-bench llama-fit-params
for tool in llama-cli llama-server llama-fit-params; do "$bin/$tool" --version; done
printf 'Built and tested Puli 1.5 CPU tools in %s\n' "$bin"
