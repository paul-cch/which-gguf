"""Build the offline Linux x86-64 expert comparison using the pinned ggml CPU libraries."""

import argparse
import gzip
import hashlib
import io
import subprocess
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
HEADERS = {
    "ggml.h": "08e576b8622d7b44f1c790ff0b64caa986c557e977c350a9e9df999ecd1ac159",
    "ggml-backend.h": "9c6ae50c00c698b4433166dc2e938863c84245a57ab2db4c99601466d8b80482",
    "ggml-alloc.h": "d759012aa9a7ec0bc9b23a690d17bb42d56d839b2131d7ac3e65d45f764eac84",
    "ggml-cpu.h": "316279e004cdeb8e6ef78599acb602bf79a8abdf897fed9fd1914808c1518c6e",
}
LIBS = {
    "libggml-base.so.1.3.0": "f13ad3bc7c8a72c680c201ad41fd1dabf9fb5f3524dad4a3217905858bee3902",
    "libggml-cpu-haswell.so": "88af35e5682bad35af8e39fbba22ac25e156f634c6a7ca848bdf27c1557689af",
    "LICENSE": "94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verified(path, expected):
    data = path.read_bytes()
    if sha(data) != expected:
        raise ValueError(f"{path.name} differs from b13638")
    return data


def package(headers, runtime, dest):
    members = {"LICENSE": (HERE.parents[1] / "LICENSE").read_bytes()}
    for name in (
        "expert_cpu.cpp",
        "expert_summary.py",
        "run-experts.sh",
        "expert-protocol.md",
        "expert-cpu.md",
    ):
        members[name] = (HERE / name).read_bytes()
    for name, expected in HEADERS.items():
        members["include/" + name] = verified(headers / name, expected)
    for name, expected in LIBS.items():
        key = {
            "libggml-base.so.1.3.0": "libggml-base.so.1",
            "LICENSE": "LICENSE-ggml",
        }.get(name, name)
        members[key] = verified(runtime / name, expected)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for key, data in members.items():
            f = root / key
            f.parent.mkdir(exist_ok=True)
            f.write_bytes(data)
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-pedantic",
                "-O2",
                "-Iinclude",
                "expert_cpu.cpp",
                "-L.",
                "-Wl,-rpath,$ORIGIN",
                "-l:libggml-cpu-haswell.so",
                "-l:libggml-base.so.1",
                "-o",
                "expert-cpu",
            ],
            cwd=root,
            check=True,
        )
        members["expert-cpu"] = (root / "expert-cpu").read_bytes()
    members["SHA256SUMS"] = "".join(
        sha(b) + "  " + k + "\n" for k, b in sorted(members.items())
    ).encode()
    with (
        dest.open("xb") as file,
        gzip.GzipFile(fileobj=file, mode="wb", filename="", mtime=0) as stream,
        tarfile.open(fileobj=stream, mode="w|") as tar,
    ):
        for name, data in sorted(members.items()):
            entry = tarfile.TarInfo("expert-cpu/" + name)
            entry.size = len(data)
            entry.mode = 0o755 if name in {"expert-cpu", "run-experts.sh"} else 0o644
            tar.addfile(entry, io.BytesIO(data))
    print(sha(dest.read_bytes()), dest.name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--headers", type=Path, required=True, help="ggml/include from b13638"
    )
    cli.add_argument(
        "--runtime",
        type=Path,
        required=True,
        help="Extracted b13638 Linux x64 CPU release",
    )
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    package(args.headers, args.runtime, args.out)
