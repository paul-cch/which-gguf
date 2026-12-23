#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")"/../.. && pwd)"
workspace="${WORKDIR:-$root/.work}"
workspace="$(cd "$workspace" && pwd)"
src="$workspace/llama.cpp"
lib="${LLAMA_LIB_DIR:-$workspace/build/bin}"
[[ "$(git -C "$src" rev-parse HEAD)" == 5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098 ]] || {
    echo 'Build the pinned llama.cpp with tools/build-planner.sh first.' >&2
    exit 1
}
mkdir -p "$workspace/ngram"
"${CXX:-c++}" -std=c++17 -Wall -Wextra -O3 -ffp-contract=off \
    -I"$src/ggml/include" "$root/tools/engram/encode.cpp" \
    -L"$lib" -Wl,-rpath,"$lib" -lggml-base -o "$workspace/ngram/encode"
