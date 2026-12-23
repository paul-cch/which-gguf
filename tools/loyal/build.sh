#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="${WORKDIR:-$here/../../.work}"
lib="${LLAMA_LIB_DIR:-$root/build/bin}"
mkdir -p "$root/loyal"
"${CXX:-c++}" -std=c++17 -O3 -Wall -Wextra "$here/verify.cpp" \
    -I"${LLAMA_SRC:-$root/llama.cpp}/ggml/include" -L"$lib" -Wl,-rpath,"$lib" \
    -lggml-base -o "$root/loyal/verify"
