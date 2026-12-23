"""Pack the offline Nano checker and the matching llama.cpp template archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LLAMA_COMMIT = "5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098"
MISTRAL_COMMIT = "001e8a39c5a0559a4da5683056bcc5547f0a2a18"
TEMPLATE = "mistralai-NemoChonk.jinja"
SOURCES = f"""Template for Mistral 5 Nano Preview, also called NemoChonk Nano 95B A7B Preview

Unmodified llama.cpp b13638 template and MIT notice
https://github.com/ggml-org/llama.cpp/blob/{LLAMA_COMMIT}/models/templates/{TEMPLATE}
https://github.com/ggml-org/llama.cpp/blob/{LLAMA_COMMIT}/LICENSE

Mistral model and license
https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/{MISTRAL_COMMIT}
https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/{MISTRAL_COMMIT}/LICENSE.md

This archive contains no weights or tokenizer. It needs no network access.
Add these options when starting llama-server from this directory.
--jinja --chat-template-file mistralai-NemoChonk.jinja

See the tests and scope at https://paul-cch.github.io/which-gguf/mistral-5-nano/
"""


def checked(file, sha256):
    data = file.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"Unexpected digest for {file.name}")
    return data


def write(folder, name, files):
    dest = folder / name
    with zipfile.ZipFile(dest, "x") as archive:
        for path, data in files.items():
            info = zipfile.ZipInfo(path)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(
                info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9
            )
    with zipfile.ZipFile(dest) as archive:
        if archive.testzip() or any(archive.read(k) != v for k, v in files.items()):
            raise ValueError("Archive verification failed")
    print(dest.name, dest.stat().st_size, hashlib.sha256(dest.read_bytes()).hexdigest())


def make(work, out):
    out.mkdir(exist_ok=True, parents=True)
    lib = work / "llama.cpp"
    index = (ROOT / "docs/mistral-5-nano/checks.json").read_bytes()
    info = json.loads(index)
    cases = json.loads(checked(work / "nemo/oracle.json", info["reference"]))["cases"]
    for row in cases:
        del row["text"]
    common = {
        TEMPLATE: checked(lib / "models/templates" / TEMPLATE, info["override"]),
        "LICENSE.llama.cpp": checked(
            lib / "LICENSE",
            "94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d",
        ),
        "LICENSE.mistral.md": checked(
            work / "nemo/LICENSE.md",
            "6fe2ba6703c7530629e338d7e6cbb5e31a3bce8140872798fd75f21f2f70d38b",
        ),
        "SOURCES.txt": SOURCES.encode(),
    }
    write(out, "nemo-template.zip", common)
    write(
        out,
        "nemo-check.pyz",
        {
            "__main__.py": (HERE / "check.py").read_bytes(),
            "LICENSE": (ROOT / "LICENSE").read_bytes(),
            "checks.json": index,
            "cases.json": json.dumps(
                cases, ensure_ascii=False, separators=(",", ":")
            ).encode(),
            **common,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("workdir", type=Path)
    cli.add_argument("--out", type=Path, default=ROOT / "dist")
    args = cli.parse_args()
    make(args.workdir, args.out)
