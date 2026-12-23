"""Make a reproducible offline Node.js converter including its checksums and license."""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs" / "loyal-6gb"
FILES = ["convert.mjs", "fold.mjs", "recipe.json"]
INSTRUCTIONS = """Loyal 6GB conversion for stock llama.cpp
==========================================

Use Node.js 22 or later. No npm dependencies or network connection required.
Open a terminal in this extracted folder. Substitute your own input path.

node convert.mjs /path/to/loyal-6gb.gguf Loyal-6GB-TQ1_0.gguf

Choose a new destination. Keep the original file. Allow 7 GB free.
Input SHA-256   fd6c4ab8bad7bd626b70c14fe139818b2501c54ced96130672afc01aed8ec079
Output SHA-256  a1affbb388bcb199bb728271bf091f2bc1dba11fe6da183c06ccc01dcb0a3b1f

Source model, Apache 2.0
https://huggingface.co/LoyalAI/loyal-6gb/tree/5a1e0aadca6e25468146e0ef18e1f191102de693

This tool folds the post-Hadamard signs into the TQ1_0 weight columns.
It preserves the ternary scales, tokenizer and chat template. It contains no
model weights. See the conversion details, Mogra AI credit and independent
verification at https://github.com/paul-cch/which-gguf/tree/main/tools/loyal

The MIT license applies to this tool. The original model and the converted
weights retain their own Apache 2.0 license.
"""


def main():
    files = {f: (PAGE / f).read_bytes() for f in FILES}
    files["README.txt"] = INSTRUCTIONS.encode()
    files["LICENSE"] = (ROOT / "LICENSE").read_bytes()
    target = PAGE / "loyal-converter.zip"
    with zipfile.ZipFile(target, "w") as archive:
        for name, body in files.items():
            entry = zipfile.ZipInfo(name, (2026, 12, 23, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(
                entry, body, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9
            )
    with zipfile.ZipFile(target) as archive:
        if sorted(archive.namelist()) != sorted(files) or any(
            archive.read(name) != contents for name, contents in files.items()
        ):
            raise ValueError("Unexpected archive contents")
    print(hashlib.sha256(target.read_bytes()).hexdigest(), target.name)


if __name__ == "__main__":
    main()
