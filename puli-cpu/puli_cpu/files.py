"""Only fetch the known snapshot when the user explicitly requests it."""

from __future__ import annotations

import hashlib
import os
import platform
import sys
from pathlib import Path
from typing import NamedTuple

REPO = "LoyalAI/Loyal-Puli-30B"
REV = "c3f0671a235f6a97c7be62a547ed7cb2117b607a"
MANIFEST = "21507c0ac2432b6b07b52a54b263d9ec848880c1093ab4de5b957ea222f9913c"
# These differ only in README.md, which the CPU runner never reads. Keep
# accepting both the original release and our separate CUDA repair folder.
LEGACY_REV = "4050012f91e3fb088446b4938b4fbb3553564bc0"
ORIGINAL_MANIFEST = "653cf2ffb831cb5c1bd9e1bedd394858b1ea7921a18c129bcb04260bf06a5f16"
PREPARED_MANIFEST = "b27f69a8025511e55a0740a2b3ce112e934f89408a50e1f3af4d24f1f666726e"
NAL = "a9ea0204df7b1a1c83b3bdef4019e388167688846f3dfa71f941ef53f0da8db3"
LICENSE = f"https://huggingface.co/{REPO}/blob/{REV}/LICENSE-NAL.txt"
MAPPED_REPO = "paulccg/Loyal-Puli-30B-AVX2"
MAPPED_REV = "47b6ff8d5b6cd4e50cf0aedd544634989d190c76"
MAPPED_MANIFEST = "0420b1246511b95e479c09dc8e0499095b1f97d5e8be0827967e2c82c0c742d8"
# New local repacks correct the name in NOTICE. All tensor hashes are unchanged.
CORRECTED_MAPPED_MANIFEST = (
    "66650d94e7a22bd16a802875a74840474fc41361471457f1abab714ce3985c7e"
)


class Snapshot(NamedTuple):
    repo: str
    revision: str
    manifest: str

    @property
    def license_url(self):
        return (
            f"https://huggingface.co/{self.repo}/blob/{self.revision}/LICENSE-NAL.txt"
        )


PULI_15 = Snapshot(
    "LoyalAI/Loyal-Puli-1.5-30B",
    "a3a0fa4d2e87904e685058327d790f532a07efcf",
    "ec050a1f22de9172e88a7d4a5b371649c4f59756fc738d239db758046d39b0cf",
)

# The Mac release adds puli_mlx.py and changes README.md. All 62 files we
# read have the same hashes. Keep the download pin and cache directory stable.
MLX_MANIFEST = "1ef41c97c49dff981e2f828f0613efd0f9374fecd324878cbc6bcc74d3e97898"
PULI_15_MANIFESTS = frozenset((PULI_15.manifest, MLX_MANIFEST))


def snapshot(release, mapped):
    if release == "1.5" and not mapped:
        return PULI_15
    if release != "1.0":
        raise ValueError("The mapped layout is only available for Puli 1.0.")
    if mapped:
        return Snapshot(MAPPED_REPO, MAPPED_REV, MAPPED_MANIFEST)
    return Snapshot(REPO, REV, MANIFEST)


COMMON = (
    "config.json",
    "tokenizer.json",
    "chat_template.jinja",
    "generation_config.json",
    "LICENSE",
    "USAGE_POLICY.md",
)
REQUIRED = (
    *COMMON,
    "pack.json",
    "embedding.st",
    "head.st",
    "scales.st",
    *(f"layer-{i:02}.st" for i in range(52)),
)


def required(mapped):
    if mapped:
        from .mapped import PARTS

        return (*COMMON, "NOTICE", "model.safetensors.index.json", *PARTS)
    return REQUIRED


def default_folder(mapped=False, release="1.0"):
    target = snapshot(release, mapped)
    cache = (
        Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        / "which-gguf"
        / "puli"
    )
    if mapped:
        return cache / ("avx2-" + MAPPED_MANIFEST[:12])
    fresh = cache / target.revision[:12]
    # Keep an existing 1.0 cache in place instead of downloading a second copy.
    old = cache / LEGACY_REV[:12]
    if release == "1.0" and not fresh.exists() and (old / "SHA256SUMS").is_file():
        return old
    return fresh


def check_host():
    if sys.platform != "linux" or platform.machine() != "x86_64":
        raise RuntimeError("The CPU runner requires x86-64 Linux.")
    flags = [
        set(line.split(":", 1)[1].split())
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("flags") and ":" in line
    ]
    if not flags or not all({"avx2", "fma"} <= cpu for cpu in flags):
        raise RuntimeError(
            "This runner needs AVX2 and FMA. Check your CPU or VM settings."
        )


def verify(path, expected):
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path.name}. Use --download or point --model-dir to the packed model."
        )
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(
            f"{path.name} differs from the expected snapshot. No inference was run."
        )


def read_manifest(directory):
    path = directory / "SHA256SUMS"
    if not path.is_file():
        raise FileNotFoundError(
            "Missing SHA256SUMS. Use --download or check --model-dir."
        )
    with path.open("rb") as f:
        raw = f.read(65537)
    return raw, hashlib.sha256(raw).hexdigest()


def select_release(directory, release=None):
    if release is not None:
        return release
    if directory is not None and (directory / "SHA256SUMS").is_file():
        _, digest = read_manifest(directory)
        if digest in PULI_15_MANIFESTS:
            return "1.5"
    return "1.0"


def check_files(directory, *, mapped=False, release="1.0"):
    target = snapshot(release, mapped)
    verify(directory / "LICENSE-NAL.txt", NAL)
    raw, digest = read_manifest(directory)
    allowed = {target.manifest}
    if mapped:
        allowed.add(CORRECTED_MAPPED_MANIFEST)
    elif release == "1.0":
        allowed.update((ORIGINAL_MANIFEST, PREPARED_MANIFEST))
    else:
        allowed.update(PULI_15_MANIFESTS)
    if digest not in allowed:
        raise ValueError(
            f"SHA256SUMS differs from the expected {target.repo} snapshot. Check --release and --model-dir."
        )
    # Parse the same bytes whose digest matched. Only the required files are used.
    files = raw.decode("utf-8").splitlines()
    hashes = {name: h for h, name in (line.split("  ") for line in files)}
    for name in required(mapped):
        verify(directory / name, hashes[name])


def download(directory, *, mapped=False, release="1.0"):
    target = snapshot(release, mapped)
    from huggingface_hub import snapshot_download

    if (
        directory.exists()
        and any(directory.iterdir())
        and directory != default_folder(mapped, release)
    ):
        raise ValueError(
            "To keep your files intact, use --download with the default cache or a new directory."
        )
    repo = target.repo
    try:
        snapshot_download(
            repo,
            revision=target.revision,
            local_dir=directory,
            token=False,
            max_workers=2,
            allow_patterns=[*required(mapped), "LICENSE-NAL.txt", "SHA256SUMS"],
        )
    except Exception as exc:
        raise RuntimeError(
            f"Could not download {repo} ({type(exc).__name__}). Check free disk space and Hub connectivity."
        ) from exc
