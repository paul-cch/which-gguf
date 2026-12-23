#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")"/../.. && pwd)"
workspace="$(cd "${WORKDIR:-$root/.work}" && pwd)"
src="$workspace/llama.cpp"
lib="${LLAMA_LIB_DIR:-$workspace/build/bin}"
cpu="${GGML_BACKEND_PATH:-$lib/libggml-cpu.so}"
[[ "$(git -C "$src" rev-parse HEAD)" == 5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098 ]] || {
    echo 'Build the pinned llama.cpp with tools/build-planner.sh first.' >&2
    exit 1
}
mkdir -p "$workspace/deep"
"${CXX:-c++}" -std=c++17 -Wall -Wextra -Werror -O2 \
    -I"$src/ggml/include" "$root/tools/deepseek/lookup.cpp" \
    "$cpu" -L"$lib" -Wl,-rpath,"$lib" -lggml-base -o "$workspace/deep/lookup"
