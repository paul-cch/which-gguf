#!/usr/bin/env bash
# Build the Neutrino-2 template test on Linux against the official llama.cpp b13638 libraries.
set -euo pipefail
if [ "$#" -ne 3 ]; then
    echo "Usage: bash build-parser.sh LLAMA_SOURCE RELEASE_DIRECTORY BINARY" >&2
    exit 2
fi
root="$(cd "$(dirname "$0")" && pwd)"
src="$(cd "$1" && pwd)"
lib="$(cd "$2" && pwd)"
test "$(git -C "$src" rev-parse HEAD)" = cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4
test -n "$3" && test ! -e "$3"
(
    cd "$lib"
    sha256sum --check <<'DIGESTS'
264c2e02f172d9564b8819268f168eec82e045177e8de0d8a249b58ff3452b26  libllama-common.so.1
416ae1dd1c3fe31d4f9860a3c5507fefd4d8127c57793b331ac6ee3b1add552b  libllama.so.1
f13ad3bc7c8a72c680c201ad41fd1dabf9fb5f3524dad4a3217905858bee3902  libggml-base.so.1
82d16a3d9bb1e29b6d909d70741651369dc0b14d9663e5c4365b2d46387a3972  libggml.so.1
DIGESTS
)
c++ -std=c++17 -O1 -Wall -Wextra "$root/parser.cpp" -isystem "$src/include" \
    -isystem "$src/common" -isystem "$src/src" -isystem "$src/ggml/include" -isystem "$src/vendor" \
    -L"$lib" -Wl,-rpath,"$lib" -lllama-common -lllama -lggml -lggml-base -o "$3"
