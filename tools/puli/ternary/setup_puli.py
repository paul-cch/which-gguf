"""Install the Puli 1.5 TQ1_G CPU kit. Download the weights only with --weights."""

from __future__ import annotations

import argparse
import ctypes
import fcntl
import hashlib
import os
import platform
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from pathlib import Path, PurePosixPath

CREDIT = "Powered by Loyal Puli 1.5 by Loyal (https://loyal.ai)"
KIT = "puli-tq1g-linux-avx2"
TAG = "puli-tq1g-v1.0.0"
RELEASE = f"https://github.com/paul-cch/which-gguf/releases/download/{TAG}"
ARCHIVE = (
    f"{KIT}.tar.gz",
    9803184,
    "3fa36ea9d5b66c7c3fda16165a1c41c4b70669b068fbdac34d78d950e9fc60dd",
)
REV = "1942c4667ec1ac4ba2c64513739f3b99390ab983"
HUB = f"https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B-GGUF/resolve/{REV}"
MODEL = (
    "Loyal-Puli-1.5-30B-TQ1_G.gguf",
    7603581504,
    "e6005c21f57c8383d57fb9cb3c44c972dde7b3c69545af1fd8d9f3ce4c52182c",
)
CHUNK = 4 << 20


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_runtime():
    require(
        platform.system() == "Linux" and platform.machine() == "x86_64",
        "Use a Linux x86-64 CPU runtime.",
    )
    flags = [
        set(line.split())
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("flags")
    ]
    wanted = {"sse4_2", "avx", "avx2", "fma", "f16c"}
    require(
        flags and all(wanted <= row for row in flags),
        "This build needs AVX2, FMA, F16C and SSE4.2.",
    )
    require(
        all(
            shutil.which(x, path="/usr/bin:/bin")
            for x in [
                "bash",
                "awk",
                "sha256sum",
                "realpath",
                "stat",
                "head",
                "grep",
                "cut",
            ]
        ),
        "Install Bash and GNU core utilities.",
    )
    for library in ("libstdc++.so.6", "libgomp.so.1"):
        ctypes.CDLL(library)


def digest(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(CHUNK), b""):
        h.update(block)
    return h.hexdigest()


def verify(path, info):
    name, size, expected = info
    require(
        path.is_file() and path.stat().st_size == size, f"Check the size of {name}."
    )
    with path.open("rb") as f:
        require(
            digest(f) == expected,
            f"SHA-256 mismatch for {name}. Keep the file separate and check the revision.",
        )
    return path


def fetch(folder, base, info):
    name, size, _ = info
    dest = folder / name
    if dest.exists() or dest.is_symlink():
        return verify(dest, info)
    partial = folder / (name + ".part")
    require(not partial.is_symlink(), "Choose a fresh download directory.")
    flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW
    with os.fdopen(os.open(partial, flags, 0o600), "r+b", buffering=0) as out:
        fcntl.flock(out, fcntl.LOCK_EX | fcntl.LOCK_NB)
        current = os.fstat(out.fileno())
        require(
            stat.S_ISREG(current.st_mode)
            and current.st_uid == os.geteuid()
            and current.st_nlink == 1,
            "Check ownership of the partial file.",
        )
        offset = out.seek(0, 2)
        require(offset <= size, "Unexpected partial file size.")
        reserve = (2 << 30) if size > 1 << 30 else (160 << 20)
        require(
            shutil.disk_usage(folder).free >= size - offset + reserve,
            "Free up disk space first. Allow 10 GB for the full setup.",
        )
        if offset < size:
            headers = {
                "Accept-Encoding": "identity",
                "User-Agent": "Which-GGUF/Puli-1.0",
            }
            if offset:
                headers["Range"] = f"bytes={offset}-"
            req = urllib.request.Request(f"{base}/{name}", headers=headers)
            print(f"{name}   {offset:,} / {size:,} bytes", file=sys.stderr, flush=True)
            with urllib.request.urlopen(req, timeout=120) as response:
                require(
                    response.geturl().startswith("https://")
                    and response.status == (206 if offset else 200),
                    "Server could not resume this download. Start in an empty folder.",
                )
                if offset:
                    require(
                        response.headers.get("Content-Range")
                        == f"bytes {offset}-{size - 1}/{size}",
                        "Unexpected byte range.",
                    )
                require(
                    response.headers.get("Content-Encoding", "identity") == "identity",
                    "Unexpected transfer encoding.",
                )
                total = response.headers.get("Content-Length")
                require(
                    total is None or int(total) == size - offset,
                    "Download size changed.",
                )
                marker = offset >> 30
                while offset < size:
                    block = response.read(min(CHUNK, size - offset))
                    require(
                        block,
                        "Connection closed early. Run the same command to resume.",
                    )
                    require(
                        out.write(block) == len(block),
                        "Short write. Check free disk space.",
                    )
                    offset += len(block)
                    if offset >> 30 > marker:
                        marker = offset >> 30
                        print(
                            f"{offset:,} / {size:,} bytes", file=sys.stderr, flush=True
                        )
                        require(
                            shutil.disk_usage(folder).free >= size - offset + reserve,
                            "Stopping to leave disk space free.",
                        )
                require(not response.read(1), "Unexpected additional bytes.")
            os.fsync(out.fileno())
        verify(partial, info)
        require(os.path.samestat(current, partial.stat()), "Partial file changed.")
        os.link(partial, dest)
        partial.unlink()
    return dest


def install(folder):
    check_runtime()
    folder = Path(folder).resolve()
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    kit = folder / KIT
    packed = fetch(folder, RELEASE, ARCHIVE)
    require(not kit.is_symlink(), "Choose a fresh install directory.")
    with (
        tempfile.TemporaryDirectory(dir=folder) as td,
        tarfile.open(packed, "r:gz") as archive,
    ):
        root = Path(td) / KIT
        root.mkdir()
        entries = archive.getmembers()
        require(
            len(entries) == 38 and sum(m.size for m in entries) < 48 << 20,
            "Unexpected package contents.",
        )
        for member in entries:
            parts = PurePosixPath(member.name).parts
            require(
                member.isfile() and parts and parts[0] == KIT and ".." not in parts,
                "Unexpected package entry.",
            )
            path = Path(td) / member.name
            path.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as src, path.open("xb") as dest:
                shutil.copyfileobj(src, dest)
            path.chmod(0o700 if member.mode & 0o100 else 0o600)
        if kit.exists():

            def contents(directory):
                result = {}
                for path in directory.rglob("*"):
                    require(
                        not path.is_symlink(), "Unexpected link in the installation."
                    )
                    if path.is_dir():
                        continue
                    require(path.is_file(), "Unexpected device in the installation.")
                    with path.open("rb") as f:
                        result[path.relative_to(directory)] = (
                            digest(f),
                            os.access(path, os.X_OK),
                        )
                return result

            require(
                contents(kit) == contents(root),
                "Existing kit differs. Use an empty folder.",
            )
        else:
            root.rename(kit)
    # Resolve the runtime libraries and exercise the CPU before fetching the GGUF.
    subprocess.run([kit / "puli", "--version"], check=True, stdout=sys.stderr)
    return kit


def weights(folder, existing=None):
    if existing is not None:
        return verify(Path(existing).expanduser().resolve(), MODEL)
    return fetch(Path(folder).resolve(), HUB, MODEL)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--dir",
        type=Path,
        default=Path("Puli"),
        help="Parent directory for the kit and optional model",
    )
    actions = cli.add_mutually_exclusive_group()
    actions.add_argument(
        "--weights", action="store_true", help="Also download Loyal's 7.60 GB model"
    )
    actions.add_argument(
        "--existing", type=Path, help="Verify and reuse this GGUF without copying it"
    )
    args = cli.parse_args()
    print(CREDIT, file=sys.stderr)
    try:
        kit = install(args.dir)
        subprocess.run([kit / "puli", "--plan"], check=True)
        if args.weights or args.existing is not None:
            model = weights(kit.parent, args.existing)
            print(f"Verified the model at {model}")
        print(f"Ready. See {kit / 'USAGE.md'}")
    except (
        OSError,
        ValueError,
        tarfile.TarError,
        subprocess.CalledProcessError,
    ) as exc:
        cli.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
