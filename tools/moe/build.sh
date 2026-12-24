#!/usr/bin/env bash
# Compile the memory-only planner against the official Linux Vulkan release.
set -euo pipefail
if [ "$#" -lt 3 ] || [ "$#" -gt 4 ]; then
    echo "Usage: bash tools/moe/build.sh LLAMA_SOURCE RELEASE_LIBDIR OUTPUT [plan|layers]" >&2
    exit 2
fi
program="${4:-plan}"
case "$program" in
    plan|layers) ;;
    *) echo "Choose plan or layers" >&2; exit 2 ;;
esac
root="$(cd "$(dirname "$0")" && pwd)"
src="$(cd "$1" && pwd)"
bin="$(cd "$2" && pwd)"
test "$(git -C "$src" rev-parse HEAD)" = cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4
test -n "$3" && test ! -e "$3"
(
    cd "$bin"
    sha256sum --check <<'DIGESTS'
416ae1dd1c3fe31d4f9860a3c5507fefd4d8127c57793b331ac6ee3b1add552b  libllama.so
30f7eaf3cf7e94ac55ec767e8c8e930a2b0db2ac43b10c086c0b4fa777a76b8f  libggml-vulkan.so
f13ad3bc7c8a72c680c201ad41fd1dabf9fb5f3524dad4a3217905858bee3902  libggml-base.so
82d16a3d9bb1e29b6d909d70741651369dc0b14d9663e5c4365b2d46387a3972  libggml.so
1d5db73cc64324b95fe58cbf09a8d4d7c33996ebe0b121179dd3004bbef6ffa0  llama-fit-params
DIGESTS
)
c++ -std=c++17 -O2 -Wall -Wextra "$root/$program.cpp" \
    -I"$src/include" -I"$src/src" -I"$src/ggml/include" \
    -L"$bin" -Wl,-rpath,"$bin" -lllama -lggml -lggml-base -o "$3"
