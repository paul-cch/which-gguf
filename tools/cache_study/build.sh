#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")"/../.. && pwd)"
workspace="${WORKDIR:-$root/.work}"
workspace="$(cd "$workspace" && pwd)"
src="$workspace/llama.cpp"
lib="$workspace/build/bin"
[[ "$(git -C "$src" rev-parse HEAD)" == 5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098 ]] || {
    echo 'Build the pinned llama.cpp with tools/build-planner.sh first.' >&2
    exit 1
}
mkdir -p "$workspace/cache-study"
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra "$root/tools/cache_study/score.cpp" \
    -I"$src/include" -I"$src/src" -I"$src/ggml/include" \
    -L"$lib" -Wl,-rpath,"$lib" -lllama -lggml-base -o "$workspace/cache-study/score"
