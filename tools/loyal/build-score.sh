#!/usr/bin/env bash
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
: "${LLAMA_SRC:?Set LLAMA_SRC to the pinned source tree}"
: "${LLAMA_LIB_DIR:?Set LLAMA_LIB_DIR to the corresponding library folder}"
: "${1:?Pass a filename for the scorer}"
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra "$here/score.cpp" \
    -I"$LLAMA_SRC/include" -I"$LLAMA_SRC/src" -I"$LLAMA_SRC/ggml/include" \
    -L"$LLAMA_LIB_DIR" -Wl,-rpath,'$ORIGIN' -lllama -lggml -lggml-base -o "$1"
