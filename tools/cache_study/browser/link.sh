#!/usr/bin/env bash
# Called from build.sh after compiling the pinned llama static libraries.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../../.." && pwd)"
src="$1"
build="$2"
dest="$root/docs/kv-lab"
mkdir -p "$dest"
score="$here/../wino_score.cpp"
printf '40dad5e42dc4087fab1436b5cabb3d471d75310c5a42316a1bb36df9fedc3718  %s\n' "$score" | sha256sum -c -
patch -s --fuzz=0 -o "$build/browser.cpp" "$score" "$here/browser.patch"
cd "$root"
em++ -O2 -DNDEBUG -ffile-prefix-map="$build"=build -ffile-prefix-map="$src"=llama.cpp \
  -ffile-prefix-map="$root"=. -msimd128 -fwasm-exceptions -std=c++17 "$build/browser.cpp" \
  -I"$src/include" -I"$src/src" -I"$src/ggml/include" \
  "$build/src/libllama.a" "$build/ggml/src/libggml.a" "$build/ggml/src/libggml-cpu.a" "$build/ggml/src/libggml-base.a" \
  --no-entry -sENVIRONMENT=worker -sEXPORT_NAME=LoadChoices -sMODULARIZE \
  -sEXPORTED_FUNCTIONS=_load_model,_compare_pair -sEXPORTED_RUNTIME_METHODS=FS \
  -sINCOMING_MODULE_JS_API=print,printErr,wasmBinary -sDYNAMIC_EXECUTION=0 \
  -sALLOW_MEMORY_GROWTH -sINITIAL_MEMORY=67108864 -sMAXIMUM_MEMORY=536870912 -sSTACK_SIZE=5242880 \
  -o "$dest/engine.js"
chmod 644 "$dest/engine.js" "$dest/engine.wasm"

ems="$(dirname "$(command -v emcc)")"
{
  printf 'llama.cpp and ggml %s\n\n' "$(git -C "$src" rev-parse HEAD)"
  cat "$src/LICENSE"
  printf '\n\nEmscripten 7.0.5\n\n'
  cat "$ems/LICENSE"
  for part in libc/musl/COPYRIGHT libcxx/LICENSE.TXT libcxxabi/LICENSE.TXT libunwind/LICENSE.TXT compiler-rt/LICENSE.TXT llvm-libc/LICENSE.TXT; do
    printf '\n\n%s\n\n' "$part"
    cat "$ems/system/lib/$part"
  done
} | sed -e 's/[[:space:]]\+$//' > "$dest/engine-licenses.txt"
sha256sum docs/kv-lab/engine.{js,wasm}
wc -c docs/kv-lab/engine.{js,wasm}
