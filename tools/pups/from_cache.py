"""Use a cached LoyalAI/Pack-of-Pups snapshot without a second copy of the weights.

Checks the snapshot and available space by default. --prepare creates only a
small input directory. This tool never downloads data or runs the unpacker.
"""

import argparse
import hashlib
import shlex
import shutil
import stat
from pathlib import Path

REVISION = "0fd0bfd5114e9bb85a1423a2908c6eac22ccdc66"
MANIFEST = "ba793eeceadd148d380ef3508f729cffa56b3bbf9aac36b3d57ad579f739123e"
INPUT_BYTES = 16_046_338_932  # Sum of the 149 files listed by Loyal.
OUTPUT_BYTES = 112_000_000_000  # Loyal's estimate, in decimal GB.
GIB = 1024**3


def small(file, limit):
    info = file.stat()
    if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= limit:
        raise ValueError(f"Unexpected size or file type for {file.name}")
    return file.read_bytes()


def audit(snapshot, *, verify=False):
    sums = small(snapshot / "SHA256SUMS", 32_768)
    if hashlib.sha256(sums).hexdigest() != MANIFEST:
        raise ValueError(f"Expected LoyalAI/Pack-of-Pups at {REVISION}")
    # The pinned manifest fixes all relative paths, including lookup/000.tern.
    files = {}
    script = None
    total = 0
    for line in sums.decode().splitlines():
        expected, name = line.split("  ", 1)
        path = snapshot / name
        info = path.stat()
        if not stat.S_ISREG(info.st_mode) or not info.st_size:
            raise ValueError(f"Expected a nonempty file at {name}")
        if name == "unpack.py":
            script = small(path, 16_384)
            if hashlib.sha256(script).hexdigest() != expected:
                raise ValueError("Checksum mismatch for unpack.py")
        elif verify:
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"Checksum mismatch for {name}")
        files[name] = path
        total += info.st_size
    if script is None or total != INPUT_BYTES or len(files) != 149:
        raise ValueError("Incomplete pack. Check this snapshot against SHA256SUMS.")
    del files["unpack.py"]
    return script, {"SHA256SUMS": snapshot / "SHA256SUMS", **files}


def outside(snapshot, dest):
    dest = dest.parent.resolve(strict=True) / dest.name
    if dest.exists() or dest.is_symlink() or not dest.name:
        raise ValueError(f"Choose a new directory for {dest}")
    model = snapshot.parent.parent if snapshot.parent.name == "snapshots" else snapshot
    if dest.is_relative_to(model):
        raise ValueError("Choose a directory outside the model and its cache")
    return dest


def prepare(dest, script, links):
    dest.mkdir(mode=0o700)
    (dest / "lookup").mkdir(mode=0o700)
    with (dest / "unpack.py").open("xb") as file:
        file.write(script)
    for name, path in links.items():
        (dest / name).symlink_to(path.absolute())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("snapshot", type=Path, help="Local snapshot directory")
    cli.add_argument(
        "--prepare", type=Path, metavar="INPUT", help="Create a linked input directory"
    )
    cli.add_argument(
        "--output",
        type=Path,
        default=Path("Pack-of-Pups-bf16"),
        help="Proposed BF16 output path, used only to check its volume",
    )
    cli.add_argument(
        "--keep-free",
        type=int,
        default=5,
        metavar="GiB",
        help="Extra free space to leave on the output disk (default 5 GiB)",
    )
    cli.add_argument(
        "--verify",
        action="store_true",
        help="Also SHA-256 every listed input (16 GB of reads)",
    )
    args = cli.parse_args()
    if args.keep_free < 0:
        cli.error("--keep-free must be at least zero")
    try:
        src = args.snapshot.resolve(strict=True)
        output = outside(src, args.output)
        dest = outside(src, args.prepare) if args.prepare is not None else None
        if output == dest:
            raise ValueError("Choose separate input and output paths")
        script, links = audit(src, verify=args.verify)
        print(f"Pack of Pups at {REVISION}")
        print(f"149 files present, {INPUT_BYTES:,} bytes in total.")
        if args.verify:
            print("All 149 SHA-256 checks passed.")
        else:
            print(
                "Manifest and unpacker hashes match. Use --verify to hash the weights."
            )
        if dest:
            prepare(dest, script, links)
            print(
                f"Created {dest} with {len(links)} symlinks and a {len(script):,}-byte copy of unpack.py."
            )
        free = shutil.disk_usage(output.parent).free
        needed = OUTPUT_BYTES + args.keep_free * GIB
        print(
            f"Output disk has {free / GIB:.2f} GiB free. Allow 112 GB plus {args.keep_free} GiB of reserve."
        )
        if free < needed:
            deficit = needed - free
            short = (
                f"{deficit / GIB:.2f} GiB"
                if deficit >= GIB / 100
                else f"{deficit:,} bytes"
            )
            print(f"Short by {short}. Choose a larger output volume before unpacking.")
            return 2
        if dest:
            print("To expand the model with Loyal's own script, run")
            print(
                shlex.join(
                    ["python3", "-I", "-B", str(dest / "unpack.py"), str(output)]
                )
            )
        else:
            print(
                "To create the linked inputs, add --prepare followed by a new directory name."
            )
    except (ValueError, OSError) as exc:
        cli.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
