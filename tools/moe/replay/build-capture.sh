#!/usr/bin/env bash
# Build against the official b13638 Linux CPU release and matching headers for CPU expert capture.
set -euo pipefail
ulimit -c 0
src=$(realpath "$1")
lib=$(realpath "$2")
out=$(realpath -m "$3")
here=$(dirname "$(realpath "$0")")
test "$(git -C "$src" rev-parse HEAD)" = cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4
git -C "$src" diff --quiet HEAD -- ggml/include include
test ! -e "$out" && test ! -L "$out" || { echo "Use a new output file" >&2; exit 1; }
"${CXX:-g++}" -std=c++17 -Wall -Wextra -Werror -O2 -DNDEBUG -pthread \
  -I"$src/include" -I"$src/ggml/include" "$here/capture.cpp" \
  -L"$lib" -lllama -lggml -lggml-base -o "$out"
sha256sum "$out"
