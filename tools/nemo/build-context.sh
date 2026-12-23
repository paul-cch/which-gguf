#!/usr/bin/env bash
set -euo pipefail
: "${WORKDIR:?Set WORKDIR to the directory containing the llama.cpp checkout}"
: "${LLAMA_LIB_DIR:?Set LLAMA_LIB_DIR to the extracted Linux b13638 binaries}"
src="$WORKDIR/llama.cpp"
lib="$LLAMA_LIB_DIR"
test "$(git -C "$src" rev-parse HEAD)" = 5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098
mkdir -p "$WORKDIR/nemo"
"${CXX:-c++}" -std=c++17 -Wall -Wextra -Werror -O2 \
    -I"$src/include" -I"$src/src" -I"$src/ggml/include" \
    "$(dirname "$0")/context.cpp" -L"$lib" -Wl,-rpath,"$lib" \
    -lllama -lggml -lggml-base -o "$WORKDIR/nemo/context"
