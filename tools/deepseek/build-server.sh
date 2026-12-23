#!/usr/bin/env bash
# Build the one-slot memory planner. This executable never runs inference.
set -euo pipefail
: "${WORKDIR:?Set WORKDIR first}"
: "${LLAMA_LIB_DIR:?Set LLAMA_LIB_DIR to the llama.cpp library directory}"
src="$WORKDIR/llama.cpp"
mkdir -p "$WORKDIR/deep"
"${CXX:-c++}" -std=c++17 -Wall -Wextra -Werror -O2 \
  -I"$src/include" -I"$src/src" -I"$src/ggml/include" \
  "$(dirname "$0")/server.cpp" -L"$LLAMA_LIB_DIR" \
  -lllama -lggml -lggml-base -o "$WORKDIR/deep/server-plan"
