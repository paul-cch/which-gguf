#!/usr/bin/env bash
# Use headers and official Linux CPU libraries from llama.cpp b13638.
set -euo pipefail
ulimit -c 0
src=$(realpath "$1")
lib=$(realpath "$2")
out=$(realpath -m "$3")
here=$(dirname "$(realpath "$0")")
test "$(git -C "$src" rev-parse HEAD)" = cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4
git -C "$src" diff --quiet HEAD -- ggml/include include src
test ! -e "$out" && test ! -L "$out" || { echo "Use a new output file" >&2; exit 1; }
"${CXX:-g++}" -std=c++17 -Wall -Wextra -Werror -O2 -pthread \
  -I"$src/include" -I"$src/src" -I"$src/ggml/include" "$here/matched_plans.cpp" \
  -L"$lib" -lllama -lggml -lggml-base -o "$out"
sha256sum "$out"
