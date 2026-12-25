#!/usr/bin/env bash
# Build the single-thread CPU worker for a browser with Wasm SIMD and exceptions.
set -euo pipefail
root="$(cd "$(dirname "$0")"/../../.. && pwd)"
src="$(cd "${1:?Pass a llama.cpp checkout at b13638}" && pwd)"
build="${2:?Pass a build directory outside the checkout}"
mkdir -p "$build"
build="$(cd "$build" && pwd)"
rev=cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4
test "$(git -C "$src" rev-parse HEAD)" = "$rev"
git -C "$src" diff --quiet HEAD
[[ "$(emcc --version)" == *"7.0.5"* ]]
flags="-O2 -DNDEBUG -ffile-prefix-map=$src=llama.cpp -fwasm-exceptions -msimd128"
emcmake cmake -S "$src" -B "$build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS_RELEASE="$flags" -DCMAKE_CXX_FLAGS_RELEASE="$flags" \
  -DLLAMA_WASM_MEM64=OFF -DLLAMA_BUILD_HTML=OFF -DGGML_NATIVE=OFF \
  -DGGML_CCACHE=OFF -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF -DBUILD_SHARED_LIBS=OFF \
  -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_OPENSSL=OFF
cmake --build "$build" --target llama -j "${JOBS:-1}"
bash "$(dirname "$0")/link.sh" "$src" "$build"
