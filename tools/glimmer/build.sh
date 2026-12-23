#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")"/../.. && pwd)"
workspace="${WORKDIR:-$root/.work}"
workspace="$(cd "$workspace" && pwd)"
src="$workspace/llama.cpp"
out="$workspace/glimmer"
lib="${LLAMA_LIB_DIR:-$workspace/build/bin}"
[[ "$(git -C "$src" rev-parse HEAD)" == 5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098 ]] || {
    echo 'Build the pinned llama.cpp with tools/build-planner.sh first.' >&2
    exit 1
}
if [[ -z "${LLAMA_LIB_DIR:-}" ]]; then
    cmake --build "$workspace/build" -j "${JOBS:-2}" --target mtmd
fi
mkdir -p "$out"
for name in activations convert context; do
    flags=(-O2)
    if [[ "$name" == convert ]]; then flags=(-O3 -fopenmp); fi
    "${CXX:-c++}" -std=c++17 -Wall -Wextra "${flags[@]}" \
        -I"$src/include" -I"$src/src" -I"$src/ggml/include" -I"$src/tools/mtmd" \
        "$root/tools/glimmer/$name.cpp" -L"$lib" -Wl,-rpath,"$lib" \
        -lmtmd -lllama -lggml -lggml-base -o "$out/$name"
done
