#!/usr/bin/env bash
# Build the small Linux companion against the official b13638 headers and shared libraries.
set -euo pipefail

src=$(realpath -- "$1")
bin=$(realpath -- "$2")
out=$(realpath -m -- "$3")
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
test "$(git -C "$src" rev-parse HEAD)" = cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4
git -C "$src" diff --quiet HEAD -- common ggml/include include src vendor
test ! -e "$out"
case "${4:-plan}" in
    plan|round) file="${4:-plan}.cpp" ;;
    *) echo "Use plan or round." >&2; exit 2 ;;
esac
c++ -O2 -Wall -Wextra -std=c++17 -fstack-protector-strong -fPIE -pie -Wl,-z,relro,-z,now \
    -I"$src/include" -I"$src/ggml/include" -I"$src/src" -I"$src/common" -I"$src/vendor" \
    "$here/$file" -L"$bin" -lllama-common -lllama -lggml -lggml-base -o "$out"
sha256sum -- "$out"
