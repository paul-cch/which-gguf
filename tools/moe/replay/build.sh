#!/usr/bin/env bash
# Build the b13638 host cache only. No tensor loading, GPU or model required.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
src="$(cd "${1:?Pass a llama.cpp checkout at b13638}" && pwd)"
out="${2:?Pass a new .wasm output path}"
[[ "$out" == *.wasm && ! -e "$out" && ! -L "$out" ]]
[[ "$(em++ --version)" == *"7.0.5"* ]]
test "$(git -C "$src" rev-parse HEAD)" = cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4
git -C "$src" diff --quiet HEAD -- src/llama-moe-cache.cpp
tmp="$(mktemp -d)"
trap 'rm -f -- "$tmp/class-lru.inc" "$tmp/replay.wasm"; rmdir -- "$tmp"' EXIT
sed -n '/^struct moe_cache_lru {$/,/^};$/p' "$src/src/llama-moe-cache.cpp" > "$tmp/class-lru.inc"
printf '5d6882d83b2115853982a1659d2b5ee1065bc0ac5b0268179aded2b2cebcf1e0  %s\n' \
  "$tmp/class-lru.inc" | sha256sum -c -
em++ -std=c++17 -Oz -fno-exceptions -fno-rtti -ffile-prefix-map="$here"=. \
  -ffile-prefix-map="$tmp"=. -I"$tmp" "$here/engine.cpp" --no-entry \
  -sSTANDALONE_WASM -sFILESYSTEM=0 -sMALLOC=emmalloc \
  -sEXPORTED_FUNCTIONS=_input_ids,_output_counts,_start_group,_route \
  -sALLOW_MEMORY_GROWTH=0 -sINITIAL_MEMORY=67108864 -sSTACK_SIZE=524288 \
  -o "$tmp/replay.wasm"
( set -o noclobber; cat "$tmp/replay.wasm" > "$out" )
sha256sum "$out"
