#!/usr/bin/env bash
# Link to the official Linux CPU server libraries. No model weights required.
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
"${CXX:-c++}" -std=c++17 -Wall -Wextra -O1 \
    -I"$src/common" -I"$src/tools/server" -I"$src/include" -I"$src/src" \
    -I"$src/ggml/include" -I"$src/tools/mtmd" -I"$src/vendor" \
    "$(dirname "$0")/tokenize.cpp" -L"$lib" -Wl,-rpath,"$lib" \
    -lllama-server-impl -lllama-common -lmtmd -lllama -lggml -lggml-base \
    -o "$WORKDIR/cascade/tokenize"
