#!/usr/bin/env bash
set -euo pipefail
: "${WORKDIR:?Set WORKDIR to the directory containing the llama.cpp checkout}"
: "${LLAMA_LIB_DIR:?Set LLAMA_LIB_DIR to the extracted Linux b13638 binaries}"
src="$WORKDIR/llama.cpp"
lib="$LLAMA_LIB_DIR"
case "$(git -C "$src" rev-parse HEAD)" in
    cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4|5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098) ;;
    *) echo "Use llama.cpp b13638 or the checked source revision." >&2; exit 1 ;;
esac
mkdir -p "$WORKDIR/cascade"
for tool in memory ../tensors; do
    "${CXX:-c++}" -std=c++17 -Wall -Wextra -Werror -O2 \
        -I"$src/include" -I"$src/src" -I"$src/ggml/include" \
        "$(dirname "$0")/$tool.cpp" -L"$lib" -Wl,-rpath,"$lib" \
        -lllama -lggml -lggml-base -o "$WORKDIR/cascade/${tool##*/}"
done
