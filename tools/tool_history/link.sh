#!/usr/bin/env bash
set -euo pipefail
src="$1"
libs="$2"
objs="$3"
dest="$4"
here="$(cd "$(dirname "$0")"&&pwd)"
test "$(git -C "$src" rev-parse HEAD)" = cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4
test "$(find "$objs" -name '*.cpp.o'|wc -l)" = 42
[[ "$(em++ --version)" == *"7.0.5"* ]]
mkdir "$dest"
em++ -Oz -std=c++17 -fwasm-exceptions -msimd128 -DNDEBUG -ffile-prefix-map="$src"=llama.cpp \
 -ffile-prefix-map="$here"=. -fdebug-compilation-dir=. -I"$src/common" -I"$src/include" -I"$src/ggml/include" -I"$src/src" -I"$src/vendor" \
 "$here/history.cpp" "$objs"/*.cpp.o \
 "$libs/src/libllama.a" "$libs/ggml/src/libggml.a" "$libs/ggml/src/libggml-cpu.a" "$libs/ggml/src/libggml-base.a" \
 --no-entry -sENVIRONMENT=worker -sEXPORT_NAME=LoadHistory -sMODULARIZE -sDYNAMIC_EXECUTION=0 -sFILESYSTEM=0 \
 -sEXPORTED_FUNCTIONS=_history_input,_history_run,_history_output -sEXPORTED_RUNTIME_METHODS=HEAPU8 \
 -sINCOMING_MODULE_JS_API=print,printErr,wasmBinary -sALLOW_MEMORY_GROWTH=0 -sINITIAL_MEMORY=67108864 -sSTACK_SIZE=5242880 \
 -o "$dest/engine.js"
sha256sum "$dest/engine.js" "$dest/engine.wasm"
wc -c "$dest/engine.js" "$dest/engine.wasm"
gzip -cn -9 "$dest/engine.wasm"|wc -c
