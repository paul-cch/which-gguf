"""Build the offline Linux KV test kit from inspected local inputs only."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import sys
import tarfile
from pathlib import Path

if __package__:
    from . import kv_choices as quiz
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import kv_choices as quiz

HERE = Path(__file__).resolve().parent
NAME = "kv-choices"
ARTIFACT = NAME + "-linux-x86_64.tar.gz"
SOURCE_FILES = (
    "kv_choices.py",
    "wino.py",
    "wino_score.cpp",
    "build-wino.sh",
    "build-wino-mixed.sh",
    "wino-mixed.patch",
    "large.py",
    "large_inputs.json",
    "kv_check.py",
)
NOTICE = {
    "LICENSE": "94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d",
    "licenses/LICENSE-jsonhpp": "c0d068392ea65358b798b8c165103560f06e9e3b38c4ab4e2d8810a7b931af86",
}
LAUNCHER = b"""#!/bin/sh
set -eu
umask 077
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
exec python3 -IB "$here/src/kv_choices.py" "$@"
"""


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checksums(files):
    return "".join(
        f"{digest(data)}  {name}\n" for name, data in sorted(files.items())
    ).encode()


def archive(files):
    out = io.BytesIO()
    with (
        gzip.GzipFile(fileobj=out, mode="wb", mtime=0, compresslevel=9) as gz,
        tarfile.open(fileobj=gz, mode="w", format=tarfile.USTAR_FORMAT) as tar,
    ):
        for name, data in sorted(files.items()):
            if name.startswith("/") or ".." in Path(name).parts:
                raise ValueError("Unexpected kit path")
            info = tarfile.TarInfo(NAME + "/" + name)
            info.size = len(data)
            info.mode = (
                0o755
                if name
                in (
                    NAME,
                    "bin/wino-score",
                    "bin/wino-score-mixed",
                    "src/build-wino.sh",
                    "src/build-wino-mixed.sh",
                )
                else 0o644
            )
            tar.addfile(info, io.BytesIO(data))
    return out.getvalue()


def build(binary, runtime, src, mixed):
    files = {
        NAME: LAUNCHER,
        "README.md": (HERE / "kv-choices.md").read_bytes(),
        "LICENSE": (HERE.parents[1] / "LICENSE").read_bytes(),
        "bin/wino-score": binary.read_bytes(),
        "bin/wino-score-mixed": mixed.read_bytes(),
    }
    quiz.require(
        digest(files["bin/wino-score"]) == quiz.SCORER, "Different wino-score binary"
    )
    quiz.require(
        digest(files["bin/wino-score-mixed"]) == quiz.MIXED_SCORER,
        "Different mixed scorer",
    )
    for name in SOURCE_FILES:
        files["src/" + name] = (HERE / name).read_bytes()
    for name in quiz.LIBS:
        data = (runtime / name).read_bytes()
        quiz.require(
            digest(data) == quiz.wino.large.SPEC["runtime"][name],
            "Different runtime library",
        )
        files["bin/" + name] = data
    for name, expected in NOTICE.items():
        data = (src / name).read_bytes()
        quiz.require(digest(data) == expected, "Different llama.cpp license")
        files["notices/llama.cpp-" + Path(name).name] = data
    files["SHA256SUMS"] = checksums(files)
    return archive(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("llama_src", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--mixed", type=Path, required=True, help="mixed scorer binary")
    args = parser.parse_args()
    data = build(args.binary, args.runtime, args.llama_src, args.mixed)
    files = {ARTIFACT: data}
    files["SHA256SUMS"] = checksums(files)
    args.out.mkdir()
    for name, payload in files.items():
        with (args.out / name).open("xb") as f:
            f.write(payload)
    print(files["SHA256SUMS"].decode().strip())


if __name__ == "__main__":
    main()
