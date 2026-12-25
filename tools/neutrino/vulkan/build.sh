#!/usr/bin/env bash
# Neutrino-2 by Fermion Research, with Daniel Oliveira's Vulkan port.
set -euo pipefail
export LC_ALL=C SOURCE_DATE_EPOCH=1796342400 GIT_TERMINAL_PROMPT=0
umask 022
printf '%s\n' 'Powered by Neutrino, Fermion Research'
if [[ $# != 1 || -z "$1" ]]; then echo "Usage: bash build.sh NEW_DIR" >&2; exit 2; fi
if [[ "$(uname -sm)" != 'Linux x86_64' ]]; then echo 'Use Linux x86-64.' >&2; exit 2; fi
for feature in sse4_2 avx avx2 fma f16c; do
 if ! grep -qw "$feature" /proc/cpuinfo; then echo "Missing $feature." >&2; exit 2; fi
done
for tool in git python3 cmake ninja c++ readelf sha256sum glslc; do
 command -v "$tool" >/dev/null || { echo "Install $tool." >&2; exit 2; }
done
jobs="${JOBS:-1}"
[[ "$jobs" =~ ^[1-9][0-9]?$ ]] || { echo 'Set JOBS to an integer from 1 to 99.' >&2; exit 2; }
here="$(cd "$(dirname "$0")" && pwd -P)"
if [[ "${LOW_RAM:-0}" == 1 ]]; then
 command -v ld >/dev/null || { echo 'Install GNU binutils.' >&2; exit 2; }
 export CMAKE_CXX_COMPILER_LAUNCHER="python3;-IB;$here/shader_build.py"
fi
mkdir -- "$1"
dest="$(cd -- "$1" && pwd -P)"
src="$dest/llama"
build="$dest/build"
git -c core.hooksPath=/dev/null -c advice.detachedHead=false clone --no-local \
 --single-branch --no-tags --branch v1.1.1 --depth 1 -- \
 "${LLAMA_MIRROR:-https://github.com/ggml-org/llama.cpp.git}" "$src"
opts=()
if [[ -n "${PATCH_DIR:-}" ]]; then opts+=(--patches "$PATCH_DIR"); fi
python3 -IB "$here/patch.py" "$src" "${opts[@]}"
shader="$src/ggml/src/ggml-vulkan/vulkan-shaders/feature-tests/integer_dot.comp"
glslc --target-env=vulkan1.3 -fshader-stage=compute "$shader" -o "$dest/integer-dot.spv"
cmake -G Ninja -S "$src" -B "$build" -DCMAKE_BUILD_TYPE=Release \
 -DCMAKE_C_FLAGS="-ffile-prefix-map=$dest=." -DCMAKE_CXX_FLAGS="-ffile-prefix-map=$dest=." \
 -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON '-DCMAKE_INSTALL_RPATH=$ORIGIN' \
 -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF \
 -DGGML_CPU=ON -DGGML_OPENMP=ON -DGGML_BACKEND_DL=OFF -DGGML_VULKAN=ON -DGGML_CUDA=OFF \
 -DGGML_SSE42=ON -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=OFF \
 -DGGML_CCACHE=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF \
 -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_SUBPROCESS=OFF \
 -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON -DFETCHCONTENT_FULLY_DISCONNECTED=ON
grep -q 'GGML_VULKAN_INTEGER_DOT_GLSLC_SUPPORT' "$build/build.ninja" || {
 echo 'This build needs glslc with GL_EXT_integer_dot_product.' >&2
 exit 2
}
cmake --build "$build" --parallel "$jobs" --target \
 ggml-vulkan test-backend-ops llama-fit-params llama-cli llama-server llama-bench
python3 -IB "$here/package.py" "$src" "$build/bin" "$dest/neutrino-linux-vulkan.tar.gz"
