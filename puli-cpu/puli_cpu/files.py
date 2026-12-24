"""Only fetch the known snapshot when the user explicitly requests it."""

from __future__ import annotations

import hashlib
import os
import platform
import sys
from pathlib import Path
from typing import NamedTuple

REPO = "LoyalAI/Loyal-Puli-30B"
REV = "4050012f91e3fb088446b4938b4fbb3553564bc0"
MANIFEST = "653cf2ffb831cb5c1bd9e1bedd394858b1ea7921a18c129bcb04260bf06a5f16"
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
    return (
        Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        / "which-gguf"
        / "puli"
        / ("avx2-" + MAPPED_MANIFEST[:12] if mapped else target.revision[:12])
    )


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


def verify(path, expected, *alternatives):
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path.name}. Use --download or point --model-dir to the packed model."
        )
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != expected and digest not in alternatives:
        raise ValueError(
            f"{path.name} differs from the expected snapshot. No inference was run."
        )


def check_files(directory, *, mapped=False, release="1.0"):
    target = snapshot(release, mapped)
    verify(directory / "LICENSE-NAL.txt", NAL)
    extra = (CORRECTED_MAPPED_MANIFEST,) if mapped else ()
    verify(directory / "SHA256SUMS", target.manifest, *extra)
    files = (directory / "SHA256SUMS").read_text().splitlines()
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
