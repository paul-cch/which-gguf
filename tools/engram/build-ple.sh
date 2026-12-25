#!/usr/bin/env bash
# Apply only to a private copy of this project’s WinoGrande scorer.
set -euo pipefail
umask 077
ulimit -c 0
src=$(realpath "$1")
lib=$(realpath "$2")
out=$(realpath -m "$3")
here=$(dirname "$(realpath "$0")")
original="$here/../cache_study/wino_score.cpp"
test "$(git -C "$src" rev-parse HEAD)" = cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4
git -C "$src" diff --quiet HEAD -- ggml/include include src
test ! -e "$out" && test ! -L "$out" || { echo "Use a new output file" >&2; exit 1; }
scratch=$(mktemp -d)
trap 'rm -f -- "$scratch/score.cpp" "$scratch/score"; rmdir "$scratch"' EXIT
test "$(sha256sum "$original" | cut -d' ' -f1)" = 40dad5e42dc4087fab1436b5cabb3d471d75310c5a42316a1bb36df9fedc3718
patch --batch --silent --fuzz=0 -o "$scratch/score.cpp" "$original" <"$here/ple-score.patch"
test "$(sha256sum "$scratch/score.cpp" | cut -d' ' -f1)" = 8ba953fdf6878f7ee47fe78c71a21e6d248d456c4b93697bb74b690cf3cc3fe6
"${CXX:-g++}" -std=c++17 -Wall -Wextra -Werror -O2 -DNDEBUG -pthread \
  -I"$src/include" -I"$src/src" -I"$src/ggml/include" "$scratch/score.cpp" \
  -L"$lib" -lllama -lggml -lggml-base -o "$scratch/score"
( set -C; cat "$scratch/score" > "$out" )
chmod 700 "$out"
sha256sum "$out"
