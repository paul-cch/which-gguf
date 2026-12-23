#!/usr/bin/env bash
# Build the Dory-enabled llama.cpp CLI, API server and memory checker on Linux x86-64.
set -euo pipefail
export LC_ALL=C TZ=UTC
pin=c7a2009584dce855eb7dece379010e89f1ceb521
src="$(realpath "${1:?Pass the pinned upstream source directory}")"
out="$(realpath -m "${2:?Pass a new build directory}")"
test "$(uname -sm)" = "Linux x86_64"
test "$(git -C "$src" rev-parse HEAD)" = "$pin"
test -z "$(git -C "$src" status --porcelain)"
test ! -e "$out" && test ! -L "$out" || { echo "Use a fresh build directory." >&2; exit 1; }
case "$src$out" in *" "*) echo "Use build paths without spaces." >&2; exit 1;; esac
SOURCE_DATE_EPOCH="$(git -C "$src" log -1 --format=%ct)"
export SOURCE_DATE_EPOCH
flags="-ffile-prefix-map=$src=llama.cpp -ffile-prefix-map=$out=build -fstack-protector-strong -D_FORTIFY_SOURCE=2"
cmake -G Ninja -B "$out" -S "$src" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS="$flags" -DCMAKE_CXX_FLAGS="$flags" \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,-z,relro,-z,now,-z,noexecstack" \
  -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_CCACHE=OFF \
  -DGGML_SSE42=ON -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_BMI2=ON \
  -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_AVX512=OFF -DGGML_OPENMP=ON \
  -DGGML_CUDA=OFF -DGGML_METAL=OFF -DGGML_BACKEND_DL=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_APP=OFF \
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
  -DLLAMA_CONNECT=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_LLGUIDANCE=OFF \
  -DFETCHCONTENT_FULLY_DISCONNECTED=ON
cmake --build "$out" --target llama-cli llama-fit-params llama-server -j "${JOBS:-1}"
for program in llama-cli llama-fit-params llama-server; do
  "$out/bin/$program" --version
done
