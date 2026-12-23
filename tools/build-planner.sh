#!/usr/bin/env bash
set -euo pipefail

rev=5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098
root="$(cd "$(dirname "$0")"/.. && pwd)"
workspace="${WORKDIR:-$root/.work}"
mkdir -p "$workspace"
workspace="$(cd "$workspace" && pwd)"
src="$workspace/llama.cpp"
build="$workspace/build"
if [[ ! -d "$src" ]]; then
    git init -q "$src"
    git -C "$src" fetch --depth 1 https://github.com/ggml-org/llama.cpp.git "$rev"
    git -C "$src" checkout --detach FETCH_HEAD
fi
[[ "$(git -C "$src" rev-parse HEAD)" == "$rev" ]] || { echo "Use a fresh WORKDIR for llama.cpp $rev" >&2; exit 1; }
cmake -S "$src" -B "$build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_CCACHE=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF \
    -DGGML_METAL=OFF -DLLAMA_OPENSSL=OFF -DBUILD_SHARED_LIBS=ON
cmake --build "$build" -j "${JOBS:-2}" --target llama-fit-params llama-completion
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra "$root/tools/planner.cpp" \
    -I"$src/include" -I"$src/src" -I"$src/ggml/include" \
    -L"$build/bin" -Wl,-rpath,"$build/bin" -lllama -lggml-base -o "$workspace/planner"
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra "$root/tools/tensors.cpp" \
    -I"$src/ggml/include" -L"$build/bin" -Wl,-rpath,"$build/bin" -lggml-base -o "$workspace/tensors"
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra "$root/tools/shape.cpp" \
    -I"$src/ggml/include" -L"$build/bin" -Wl,-rpath,"$build/bin" -lggml-base -o "$workspace/shape"
