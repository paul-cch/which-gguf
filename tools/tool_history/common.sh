#!/usr/bin/env bash
# Compile the template engine and tool parsers from b13638 for Wasm.
set -euo pipefail
src="$(cd "$1"&&pwd)"
dir="$2"
test "$(git -C "$src" rev-parse HEAD)" = cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4
git -C "$src" diff --quiet HEAD -- common ggml/include include vendor src
[[ "$(em++ --version)" == *"7.0.5"* ]]
mkdir "$dir"
out="$(cd "$dir"&&pwd)"
units=(json json-schema json-schema-to-grammar common trie unicode peg-parser chat-auto-parser-generator chat-auto-parser-helpers chat-diff-analyzer chat-peg-parser chat-tts-norm chat)
(
 cd "$src/common"
 git_files="$(git ls-files 'jinja/*.cpp' 'parsers/*.cpp')"
 mapfile -t extras <<< "$git_files"
 for file in $(printf '%s.cpp\n' "${units[@]}") "${extras[@]}"; do
  test -s "$file"
  name="${file//\//-}"
  echo "Compiling $file"
  if ! em++ -std=c++17 -Oz -fwasm-exceptions -msimd128 -DNDEBUG \
   -ffile-prefix-map="$src"=llama.cpp -fdebug-compilation-dir=. \
   -I. -I../include -I../ggml/include -I../src -I../vendor \
   -c "$file" -o "$out/$name.o" 2>"$out/$name.log";then
   echo "$file" >> "$out/failed"
   tail -8 "$out/$name.log" >&2
  fi
 done
)
test ! -e "$out/failed"
echo "Common library object count $(find "$out" -name '*.o'|wc -l)"
