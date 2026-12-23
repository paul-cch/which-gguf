#!/usr/bin/env bash
# Use headers and prebuilt server libraries from the same llama.cpp b13638 release.
set -euo pipefail
: "${WORKDIR:?Set WORKDIR to the directory containing the llama.cpp checkout}"
: "${LLAMA_LIB_DIR:?Set LLAMA_LIB_DIR to the extracted Linux b13638 binaries}"
src="$WORKDIR/llama.cpp"
lib="$LLAMA_LIB_DIR"
test "$(git -C "$src" rev-parse HEAD)" = 5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098
mkdir -p "$WORKDIR/nemo"
"${CXX:-c++}" -std=c++17 -Wall -Wextra -O2 \
    -I"$src/common" -I"$src/tools/server" -I"$src/include" -I"$src/src" \
    -I"$src/ggml/include" -I"$src/tools/mtmd" -I"$src/vendor" \
    "$(dirname "$0")/render.cpp" -L"$lib" -Wl,-rpath,"$lib" \
    -lllama-server-impl -lllama-common -lmtmd -lllama -lggml -lggml-base \
    -o "$WORKDIR/nemo/render"
