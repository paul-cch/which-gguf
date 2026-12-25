#!/usr/bin/env bash
# Keep the original scorer byte-for-byte unchanged for the published Qwen4 run.
set -euo pipefail
test "$#" = 3 || { echo 'Usage: build-wino-mixed.sh LLAMA_SOURCE LLAMA_LIBS OUTPUT' >&2; exit 2; }
here="$(dirname "$(realpath "$0")")"
work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT
(
  cd "$here"
  echo '40dad5e42dc4087fab1436b5cabb3d471d75310c5a42316a1bb36df9fedc3718  wino_score.cpp' | sha256sum --quiet --check -
  patch --batch --fuzz=0 --output="$work/wino_score.cpp" wino_score.cpp < wino-mixed.patch
  cp build-wino.sh "$work/"
)
bash "$work/build-wino.sh" "$@"
