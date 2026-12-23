#!/usr/bin/env bash
set -euo pipefail
: "${DORY_SRC:?Set DORY_SRC to the pinned Dory llama.cpp checkout}"
: "${DORY_BIN:?Set DORY_BIN to its shared-library build/bin directory}"
test "$(git -C "$DORY_SRC" rev-parse HEAD)" = c7a2009584dce855eb7dece379010e89f1ceb521
test -z "$(git -C "$DORY_SRC" status --porcelain --untracked-files=no)"
"${CXX:-c++}" -std=c++17 -Wall -Wextra -Werror -O2 \
  -I"$DORY_SRC/include" -I"$DORY_SRC/ggml/include" \
  "$(dirname "$0")/header.cpp" -L"$DORY_BIN" -lggml-base \
  -o "${1:?Supply the path to the output program}"
