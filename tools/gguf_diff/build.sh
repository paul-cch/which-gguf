#!/usr/bin/env bash
# Link the same metadata reader for the command line and a local browser worker.
set -euo pipefail
root="$(cd "$(dirname "$0")"/../.. && pwd)"
workspace="${WORKDIR:-$root/.work}"
workspace="$(cd "$workspace" && pwd)"
src="$workspace/llama.cpp"
build="$workspace/build"
out="${OUTDIR:-$root/docs/gguf-diff}"
rev=$(sed -n 's/^rev=//p' "$root/tools/build-planner.sh")
[[ "$(git -C "$src" rev-parse HEAD)" == "$rev" ]] || { echo "Run tools/build-planner.sh first" >&2; exit 1; }
cd "$root"
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra tools/tensors.cpp -I"$src/ggml/include" \
    -L"$build/bin" -Wl,-rpath,"$build/bin" -lggml-base -o "${NATIVE_OUT:-$workspace/tensor-layout}"
if [[ "${1:-}" == --native ]]; then exit 0; fi
[[ "$(emcc --version)" == *"7.0.5"* ]] || { echo "Use emsdk 7.0.5 for this snapshot" >&2; exit 1; }
# Use the ggml library built by tools/build-browser.sh. No model backend is needed.
em++ -m64 -Oz -DNDEBUG -ffile-prefix-map="$root"=. -msimd128 -fwasm-exceptions -std=c++17 tools/tensors.cpp \
    -I"$src/ggml/include" "$workspace/wasm-build/ggml/src/libggml-base.a" \
    -sENVIRONMENT=worker -sEXPORT_NAME=LoadLayout -sMODULARIZE -sINVOKE_RUN=0 -sEXPORTED_RUNTIME_METHODS=FS,callMain \
    -sINCOMING_MODULE_JS_API=print,printErr,wasmBinary -sDYNAMIC_EXECUTION=0 -sALLOW_MEMORY_GROWTH \
    -sINITIAL_MEMORY=33554432 -sMAXIMUM_MEMORY=402653184 -sSTACK_SIZE=5242880 -o "$out/reader.js"
chmod 644 "$out/reader.js" "$out/reader.wasm"
