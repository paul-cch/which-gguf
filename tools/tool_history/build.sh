#!/usr/bin/env bash
# Build the b13638 Wasm worker from a clean checkout into a new directory.
set -euo pipefail
src="$(cd "${1:?Pass a llama.cpp checkout at b13638}" && pwd)"
target="${2:?Pass a new build directory outside the checkout}"
here="$(cd "$(dirname "$0")" && pwd)"
test "$(git -C "$src" rev-parse HEAD)" = cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4
git -C "$src" diff --quiet HEAD
[[ "$(emcc --version)" == *"7.0.5"* ]]
mkdir "$target"
build="$(cd "$target" && pwd)"
flags="-O2 -DNDEBUG -ffile-prefix-map=$src=llama.cpp -fwasm-exceptions -msimd128"
emcmake cmake -S "$src" -B "$build/lib" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS_RELEASE="$flags" -DCMAKE_CXX_FLAGS_RELEASE="$flags" \
  -DLLAMA_WASM_MEM64=OFF -DLLAMA_BUILD_HTML=OFF -DGGML_NATIVE=OFF \
  -DGGML_CCACHE=OFF -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF -DBUILD_SHARED_LIBS=OFF \
  -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_OPENSSL=OFF
cmake --build "$build/lib" --target llama -j "${JOBS:-1}"
bash "$here/common.sh" "$src" "$build/common"
bash "$here/link.sh" "$src" "$build/lib" "$build/common" "$build/web"
