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
case "${PULI_RELEASE:-1.0}" in
    1.0) subdir=puli ;;
    1.5) subdir=puli-1.5 ;;
    *) echo 'Set PULI_RELEASE to 1.0 or 1.5.' >&2; exit 1 ;;
esac
dest="${PULI_LIBRARY:-$workspace/$subdir/pack.so}"
mkdir -p "$(dirname "$dest")"
exec 9>"$(dirname "$dest")/puli.lock"
flock -n 9 || { echo 'A conversion is using this directory.' >&2; exit 1; }
"${CXX:-c++}" -std=c++17 -Wall -Wextra -O3 -march=native -ffp-contract=off -fPIC -shared \
    -I"$src/ggml/include" "$root/tools/puli/pack.cpp" \
    -L"$lib" -Wl,-rpath,"$lib" -lggml-base -o "$dest"
