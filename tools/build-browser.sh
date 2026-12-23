#!/usr/bin/env bash
# Build the on-demand, CPU-only browser planner with Emscripten 7.0.5.
set -euo pipefail

root="$(cd "$(dirname "$0")"/.. && pwd)"
workspace="${WORKDIR:-$root/.work}"
workspace="$(cd "$workspace" && pwd)"
src="$workspace/llama.cpp"
build="$workspace/wasm-build"
rev=$(sed -n 's/^rev=//p' "$root/tools/build-planner.sh")
[[ "$(git -C "$src" rev-parse HEAD)" == "$rev" ]] || { echo "Run tools/build-planner.sh first" >&2; exit 1; }
[[ "$(emcc --version)" == *"7.0.5"* ]] || { echo "Use emsdk 7.0.5 for this snapshot" >&2; exit 1; }

# On a single CPU backend the cross-device input pool can start smaller.
# This bounds the worker's scheduler scratch space even on large models.
flags="-Oz -DNDEBUG -DGGML_SCHED_MAX_SPLIT_INPUTS=4 -ffile-prefix-map=$src=llama.cpp -fwasm-exceptions -msimd128"
emcmake cmake -S "$src" -B "$build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS_RELEASE="$flags" -DCMAKE_CXX_FLAGS_RELEASE="$flags" \
  -DLLAMA_WASM_MEM64=ON -DLLAMA_BUILD_HTML=OFF -DGGML_NATIVE=OFF \
  -DGGML_CCACHE=OFF -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF -DBUILD_SHARED_LIBS=OFF \
  -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_OPENSSL=OFF
cmake --build "$build" --target llama -j "${JOBS:-2}"
cd "$root"
em++ -m64 -Oz -DNDEBUG -ffile-prefix-map="$root"=. -msimd128 -fwasm-exceptions -std=c++17 tools/planner.cpp \
  -I"$src/include" -I"$src/src" -I"$src/ggml/include" \
  "$build/src/libllama.a" "$build/ggml/src/libggml.a" "$build/ggml/src/libggml-cpu.a" "$build/ggml/src/libggml-base.a" \
  -sENVIRONMENT=worker -sEXPORT_NAME=LoadPlanner -sMODULARIZE -sINVOKE_RUN=0 -sEXPORTED_RUNTIME_METHODS=FS,callMain \
  -sINCOMING_MODULE_JS_API=print,printErr,wasmBinary \
  -sDYNAMIC_EXECUTION=0 -sALLOW_MEMORY_GROWTH -sINITIAL_MEMORY=67108864 -sMAXIMUM_MEMORY=536870912 -sSTACK_SIZE=5242880 \
  -o docs/planner.js
chmod 644 docs/planner.wasm docs/planner.js

# Include the upstream licenses for the code linked into the Wasm module.
ems="$(dirname "$(command -v emcc)")"
{
  printf 'llama.cpp and ggml %s\n\n' "$rev"
  cat "$src/LICENSE"
  printf '\n\nEmscripten 7.0.5\n\n'
  cat "$ems/LICENSE"
  for part in libc/musl/COPYRIGHT libcxx/LICENSE.TXT libcxxabi/LICENSE.TXT libunwind/LICENSE.TXT compiler-rt/LICENSE.TXT llvm-libc/LICENSE.TXT; do
    printf '\n\n%s\n\n' "$part"
    cat "$ems/system/lib/$part"
  done
} | sed -e 's/[[:space:]]\+$//' > docs/engine-licenses.txt
