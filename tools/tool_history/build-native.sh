#!/usr/bin/env bash
# Link the small replay bridge against matching shared libraries on Linux.
set -euo pipefail
src="$(cd "${1:?Pass a llama.cpp checkout}" && pwd)"
libs="$(cd "${2:?Pass its shared library directory}" && pwd)"
target="${3:?Pass a new output file}"
here="$(cd "$(dirname "$0")" && pwd)"
case "$(git -C "$src" rev-parse HEAD)" in
  cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4|c7a2009584dce855eb7dece379010e89f1ceb521) ;;
  *) echo "Use a revision from README.md" >&2; exit 1 ;;
esac
git -C "$src" diff --quiet HEAD -- common ggml/include include vendor src
test ! -e "$target" && test ! -L "$target" || exit 1
c++ -O1 -std=c++17 -I"$src/common" -I"$src/include" -I"$src/ggml/include" -I"$src/vendor" \
    "$here/history.cpp" -L"$libs" -lllama-common -lllama -lggml -lggml-base -o "$target"
