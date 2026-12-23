#!/usr/bin/env bash
# Same prompt windows and scoring positions as the Engram comparison.
set -euo pipefail
root="$(cd "$(dirname "$0")"/../.. && pwd)"
workspace="${WORKDIR:-$root/.work}"
src="${LLAMA_SRC:-$workspace/llama.cpp}"
lib="${LLAMA_LIB_DIR:-$workspace/build/bin}"
mkdir -p "$workspace/pups"
"${CXX:-c++}" -std=c++17 -Wall -Wextra -Werror -O2 -DGGUF_PREDICT_PARAMETERS=55518065792ULL \
    -I"$src/include" -I"$src/src" -I"$src/ggml/include" "$root/tools/engram/predict.cpp" \
    -L"$lib" -lllama -lggml -lggml-base -o "$workspace/pups/predict"
