"""CMake launcher for GCC on low-memory Linux machines.

Split only the largest generated read-only Vulkan shader table. No GLSL or
SPIR-V is changed. Each translation unit includes the same declarations.
"""

from __future__ import annotations

import os
import re
import subprocess as sp
import sys
import tempfile
from pathlib import Path


def main(args):
    source = Path(args[-1])
    if source.name != "mul_mm.comp.cpp":
        os.execvp(args[0], args)
    if args[-2] != "-c" or not all(f in args for f in ("-o", "-MD", "-MF", "-MT")):
        raise ValueError("Unexpected GCC command. Try the standard build.")
    out = Path(args[args.index("-o") + 1])
    dep = Path(args[args.index("-MF") + 1])
    head = b'#include "ggml-vulkan-shaders.hpp"\n\n'
    token = b"const uint64_t "
    raw = source.read_bytes()
    prefix, *blocks = raw.split(token)
    pattern = rb"(\w+)_len = (\d+);\nconst unsigned char \1_data\[\2\] = \{\n[0-9a-fx,\n]+};\n+"
    if (
        prefix != head
        or not blocks
        or not all(re.fullmatch(pattern, b) for b in blocks)
    ):
        raise ValueError("Unexpected generated shader source. Try the standard build.")
    compiler = args[: args.index("-MD")]
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        objects = []
        for i in range(0, len(blocks), 48):
            part = Path(tmp) / f"vulkan-mul-mm-{i:04d}.cpp"
            part.write_bytes(
                head + b"".join(token + block for block in blocks[i : i + 48])
            )
            obj = part.with_suffix(".o")
            sp.run([*compiler, "-c", part, "-o", obj], check=True)
            objects.append(obj)
        sp.run(["ld", "-r", "-o", out, *objects], check=True)
        # Let the compiler quote the real header and source paths in Ninja's depfile.
        sp.run([*compiler, "-M", "-MT", out, "-MF", dep, source], check=True)
    print(f"Compiled {len(blocks)} SPIR-V arrays in {len(objects)} parts.")


if __name__ == "__main__":
    main(sys.argv[1:])
