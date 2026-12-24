#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C
: "${WORKDIR:?Set WORKDIR to the working directory}"
: "${LLAMA_LIB_DIR:?Set LLAMA_LIB_DIR to the llama.cpp library directory}"
dir="$WORKDIR/pups"
mkdir -p "$dir"
"${CXX:-c++}" -std=c++17 -O3 -march=haswell -ffp-contract=off -fPIC -shared \
    -Wall -Wextra -Werror -I"$WORKDIR/llama.cpp/ggml/include" \
    "$(dirname "$0")/expert.cpp" -L"$LLAMA_LIB_DIR" -lggml-base \
    -o "$dir/expert.so"
