#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")"/../../.. && pwd)"
workspace="${WORKDIR:-$root/.work}"
workspace="$(cd "$workspace" && pwd)"
src="$workspace/llama.cpp"
out="$workspace/loyal-mtp"
lib="${LLAMA_LIB_DIR:-$workspace/build/bin}"
[[ "$(git -C "$src" rev-parse HEAD)" == 5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098 ]] || {
    echo 'Build the pinned llama.cpp with tools/build-planner.sh first.' >&2
    exit 1
}
mkdir -p "$out"
"${CXX:-c++}" -std=c++17 -Wall -Wextra -O2 \
    -I"$src/include" -I"$src/src" -I"$src/ggml/include" \
    "$root/tools/loyal/mtp/plan.cpp" -L"$lib" -Wl,-rpath,"$lib" \
    -lllama -lggml -lggml-base -o "$out/plan"
