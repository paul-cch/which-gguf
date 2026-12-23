#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")"/../.. && pwd)"
workspace="${WORKDIR:-$root/.work}"
src="${LLAMA_SRC:-$workspace/llama.cpp}"
lib="${LLAMA_LIB_DIR:-$workspace/build/bin}"
mkdir -p "$workspace/ngram"
"${CXX:-c++}" -std=c++17 -Wall -Wextra -O2 \
    -I"$src/include" -I"$src/src" -I"$src/ggml/include" "$root/tools/engram/predict.cpp" \
    -L"$lib" -Wl,-rpath,"$lib" -lllama -lggml -lggml-base -o "$workspace/ngram/predict"
