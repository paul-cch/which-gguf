"""Check Loyal Puli 1.0 and 1.5 locally before running the packed CUDA model.

Python 3.11+. Run with -I in a trusted environment. The default computes the
global KV reservation using only the standard library. --gpu runs tiny kernels.
--prepare makes a separate folder for the known README mismatch, reusing
the weights. This program never imports code from the model directory.
MIT license, Which GGUF?
"""

import argparse
import hashlib
import os
import shutil
import sys
from pathlib import Path
from typing import NamedTuple


class Release(NamedTuple):
    name: str
    repo: str
    revision: str
    manifest: str
    context: int
    prompt: int
    cap: int
    packed: int
    download: int


ORIGINAL = Release(
    "Loyal Puli 30B",
    "LoyalAI/Loyal-Puli-30B",
    "c3f0671a235f6a97c7be62a547ed7cb2117b607a",
    "21507c0ac2432b6b07b52a54b263d9ec848880c1093ab4de5b957ea222f9913c",
    131_072,
    61,
    256,
    6_969_237_368,
    6_998_527_918,
)
PULI_15_FIRST = Release(
    "Loyal Puli 1.5",
    "LoyalAI/Loyal-Puli-1.5-30B",
    "a3a0fa4d2e87904e685058327d790f532a07efcf",
    "ec050a1f22de9172e88a7d4a5b371649c4f59756fc738d239db758046d39b0cf",
    1_048_576,
    157,
    512,
    6_953_901_944,
    6_984_170_318,
)
# The Mac release changed only README.md and added puli_mlx.py. Verify
# each complete download against its own list, including all runner code.
PULI_15 = PULI_15_FIRST._replace(
    revision="0a1513241ed08e53fcc3e6695f7bb0b69249c4a4",
    manifest="1ef41c97c49dff981e2f828f0613efd0f9374fecd324878cbc6bcc74d3e97898",
    download=6_984_185_783,
)
RELEASES = {"1.0": ORIGINAL, "1.5": PULI_15}
# Only the 23 December Puli 1.0 snapshot can use the separate repair folder.
LEGACY_REV = "4050012f91e3fb088446b4938b4fbb3553564bc0"
MANIFEST = "653cf2ffb831cb5c1bd9e1bedd394858b1ea7921a18c129bcb04260bf06a5f16"
UPDATED = "b27f69a8025511e55a0740a2b3ce112e934f89408a50e1f3af4d24f1f666726e"
OLD_CARD = "905a005975929276a8fd3ac64d2f611c745c1866eed9f22715022116896097f7"
CARD = "bdabbf40dfbf68a6320190b45977e0046590b151bbe7addca483fdcdb4410441"
LICENSE = "a9ea0204df7b1a1c83b3bdef4019e388167688846f3dfa71f941ef53f0da8db3"
NCL = "8055b85ae95cf7145d2265bae1ef3ed5ea5d4c66ad3b8c1cccd77ffade1166af"
MIB, GIB = 2**20, 2**30


def global_cache(prompt, reply, context=ORIGINAL.context):
    """BF16 keys and values for all 13 full-attention layers in streaming.py."""
    if not 0 < prompt < context or (reply is not None and reply < 1):
        raise ValueError("Leave at least one token each for the prompt and reply.")
    limit = min(context, prompt + reply) if reply is not None else context
    return limit * 13 * 2 * 2 * 128 * 2


def check_file(path, expected):
    if not path.is_file():
        raise ValueError(f"Missing file {path.name}. Use the full pinned repository.")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Different {path.name}. Check the revision and download.")


def read_manifest(path):
    if not path.is_file():
        raise ValueError("Missing SHA256SUMS. Use the complete model folder.")
    with path.open("rb") as f:
        raw = f.read(65537)
    digest = hashlib.sha256(raw).hexdigest()
    if digest in (MANIFEST, UPDATED):
        return ORIGINAL._replace(
            revision=LEGACY_REV, manifest=digest, download=6_998_527_378
        ), raw
    for release in (*RELEASES.values(), PULI_15_FIRST):
        if digest == release.manifest:
            return release, raw
    raise ValueError("Unknown SHA256SUMS. Check the revision. No files changed.")


def checked_manifest(raw):
    fingerprint = hashlib.sha256(raw).hexdigest()
    if fingerprint in (ORIGINAL.manifest, PULI_15.manifest, PULI_15_FIRST.manifest):
        return raw
    if fingerprint not in (MANIFEST, UPDATED):
        raise ValueError("Different SHA256SUMS. Check the revision.")
    revised = raw.replace(
        (OLD_CARD + "  README.md").encode(), (CARD + "  README.md").encode()
    )
    if hashlib.sha256(revised).hexdigest() != UPDATED:
        raise ValueError("Unexpected README entry.")
    return revised


def check_directory(path, destination=None, *, release=None):
    path = path.resolve(strict=True)
    if destination is not None and (
        destination.exists()
        or destination.is_symlink()
        or destination.resolve().is_relative_to(path)
    ):
        raise ValueError("Choose a new folder outside the source directory.")
    model, raw = read_manifest(path / "SHA256SUMS")
    if release is not None and release != model:
        raise ValueError("The selected release differs from the model folder.")
    check_file(path / "LICENSE-NAL.txt", LICENSE)
    if model.repo == ORIGINAL.repo:
        check_file(path / "LICENSE-NCL.txt", NCL)
    revised = checked_manifest(raw)
    if model.revision == LEGACY_REV:
        check_file(path / "README.md", CARD)
    if revised == raw:
        if destination is not None:
            raise ValueError(
                "This release needs no repair. Omit --prepare to check every file."
            )
    else:
        print(
            "The 23 December list expects an older README. The card matches the affected release."
        )
    entries = [line.split("  ") for line in revised.decode().splitlines()]
    for expected, name in entries:
        check_file(path / name, expected)
    if revised != raw and destination is None:
        raise ValueError(
            "The other 71 entries match. Loyal's check will fail on README.md. "
            "Add --prepare Puli-checked to create a separate folder."
        )
    if destination is not None:
        # Never change the original. Copy small files so unpack.py resolves
        # __file__ here. Link the 55 packed files and the 28 MB tokenizer.
        destination.mkdir(mode=0o700)
        for expected, name in [
            *entries,
            (LICENSE, "LICENSE-NAL.txt"),
            (NCL, "LICENSE-NCL.txt"),
        ]:
            source, out = path / name, destination / name
            if name.endswith(".st") or name == "tokenizer.json":
                out.symlink_to(source)
            else:
                body = source.read_bytes()
                if hashlib.sha256(body).hexdigest() != expected:
                    raise ValueError(f"{name} changed during preparation.")
                with out.open("xb") as stream:
                    stream.write(body)
        for name, data in (("SOURCE-SHA256SUMS", raw), ("SHA256SUMS", revised)):
            with (destination / name).open("xb") as stream:
                stream.write(data)
        print(
            "Created a separate folder. Only the README checksum differs. Keep the source files in place."
        )
    return len(entries)


def dependencies():
    # The upstream loader imports all of these even for a short prompt.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    from importlib import import_module
    from importlib.metadata import version

    for name in ("torch", "triton", "safetensors", "transformers", "tokenizers"):
        import_module(name)
        print(f"{name} {version(name)}")
    muse = "transformers.models.muse_glimmer."
    for module, names in (
        ("safetensors.torch", ("load_file", "save_file")),
        ("transformers", ("AutoTokenizer", "DynamicCache")),
        (muse + "configuration_muse_glimmer", ("MuseGlimmerTextConfig",)),
        (
            muse + "modeling_muse_glimmer",
            (
                "MuseGlimmerTextModel",
                "MuseGlimmerTextRotaryEmbedding",
                "apply_rotary_pos_emb",
            ),
        ),
    ):
        package = import_module(module)
        for symbol in names:
            getattr(package, symbol)
    print("Found the Muse Glimmer classes and file readers.")


def _plus_one(source, dest):
    # Decorated lazily, so the file also runs with standard Python.
    index = tl.arange(0, 512)
    tl.store(dest + index, tl.load(source + index) + 1.0)


def small_kernels(torch):
    global tl
    import triton
    import triton.language as tl

    def tensor(n, heads, value):
        return torch.full(
            (1, n, heads, 128), value, dtype=torch.bfloat16, device="cuda"
        )

    x = tensor(2, 2, 1)
    y = torch.zeros_like(x)
    triton.jit(_plus_one)[(1,)](x, y)
    torch.testing.assert_close(y, x + 1, atol=0, rtol=0)
    print("Triton compiled and ran a small BF16 kernel.")
    # Same head counts, layout and call signatures as Loyal's streaming.py and
    # fa.py. Constant values make the expected result independent of softmax.
    q, k, v = tensor(2, 32, 0), tensor(2, 2, 0), tensor(2, 2, 1)
    out = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        is_causal=True,
        enable_gqa=True,
        scale=128**-0.5,
    )
    torch.testing.assert_close(out.transpose(1, 2), torch.ones_like(q))
    for left in (2047, -1):
        decoded, _, _, _, _ = torch.ops.aten._flash_attention_forward(
            q[:, :1],
            k,
            v,
            None,
            None,
            1,
            2,
            0.0,
            True,
            False,
            window_size_left=left,
            window_size_right=0,
        )
        torch.testing.assert_close(decoded, torch.ones_like(q[:, :1]))
    torch.cuda.synchronize()
    print(
        "Tiny prefill, sliding-window and full-attention calls returned the expected values."
    )


def gpu(cache, packed):
    import torch

    if sys.platform != "linux":
        raise RuntimeError(
            "Use Linux with a compatible NVIDIA driver and CUDA PyTorch."
        )
    if not torch.version.cuda or not torch.cuda.is_available():
        raise RuntimeError(
            "No CUDA device visible to PyTorch. Check nvidia-smi and your PyTorch build."
        )
    major, minor = torch.cuda.get_device_capability()
    print(f"CUDA {torch.version.cuda}, device capability {major}.{minor}")
    if major < 8 or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError(
            "This test needs native BF16 and NVIDIA compute capability 8.0 or later."
        )
    with torch.inference_mode():
        small_kernels(torch)
    free, total = torch.cuda.memory.mem_get_info()
    print(f"After these tests {free / GIB:.2f} GiB free of {total / GIB:.2f} GiB VRAM.")
    difference = free - packed - cache
    print(
        f"Free VRAM minus packed file sizes and global cache = {difference / GIB:+.2f} GiB."
    )
    if difference <= 0:
        raise RuntimeError(
            "No room left in this comparison. Free GPU memory or lower the token budget."
        )
    print(
        "Allow extra space for sliding layers, temporary weights, CUDA and the allocator."
    )
    print("Only a real run can establish peak use and whether the model fits.")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--release",
        choices=RELEASES,
        help="Defaults to 1.0. With --model-dir the manifest identifies the version.",
    )
    cli.add_argument(
        "--prompt-tokens",
        type=int,
        help="Include the template. Default 61 for 1.0 or 157 for 1.5.",
    )
    cli.add_argument(
        "--max-tokens", type=int, help="Reply cap. Default 256 for 1.0 or 512 for 1.5."
    )
    cli.add_argument(
        "--model-dir", type=Path, help="Verify an existing pinned Puli folder"
    )
    cli.add_argument(
        "--prepare",
        type=Path,
        help="Make a new run folder with the pinned README checksum",
    )
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument(
        "--imports", action="store_true", help="Check Python dependencies"
    )
    mode.add_argument(
        "--gpu", action="store_true", help="Check dependencies and run tiny CUDA tests"
    )
    args = cli.parse_args(argv)
    if args.prepare is not None and (
        args.model_dir is None or args.gpu or args.imports
    ):
        cli.error("Use --prepare with --model-dir alone.")
    if sys.version_info < (3, 11):  # noqa: UP036 - also distributed outside the project
        cli.error("Use Python 3.11 or later.")
    model = RELEASES[args.release or "1.0"]
    if args.model_dir is not None:
        detected, _ = read_manifest(args.model_dir / "SHA256SUMS")
        if args.release and model.repo != detected.repo:
            cli.error(
                f"This folder is for {detected.name}. Omit --release to detect it."
            )
        model = detected
    prompt = model.prompt if args.prompt_tokens is None else args.prompt_tokens
    cap = model.cap if args.max_tokens is None else args.max_tokens
    if not 1 <= prompt < model.context or not 1 <= cap <= model.context:
        cli.error(
            f"Choose 1 to {model.context - 1} prompt tokens and a reply cap of 1 to {model.context}."
        )
    cache = global_cache(prompt, cap, model.context)
    default = global_cache(prompt, None, model.context)
    print(f"Powered by {model.name} by Loyal (https://loyal.ai)")
    print(f"Checking settings for {model.repo} at {model.revision}")
    print(f"Global KV cache with {prompt} input tokens and --max-tokens {cap}")
    if prompt + cap > model.context:
        print(f"  The configured limit leaves {model.context - prompt} reply tokens.")
    print(f"  {cache / MIB:.2f} MiB capped, {default / MIB:.0f} MiB uncapped")
    if model.repo == PULI_15.repo:
        print(
            "  The uncapped CUDA runner uses 1,048,576 positions. Loyal advertises 131,072."
        )
        if prompt + cap > 131072:
            print(
                "  This setting exceeds the advertised context. Long-context quality is untested."
            )
    print(
        "This counts 13 full-attention layers only. The 39 sliding layers use additional memory."
    )
    if args.model_dir is not None:
        count = check_directory(args.model_dir, args.prepare, release=model)
        print(
            f"Verified the model license, checksum manifest and {count} listed files."
        )
    else:
        free = shutil.disk_usage(".").free
        print(
            f"Disk here has {free / GIB:.2f} GiB free. A fresh download takes {model.download / GIB:.2f} GiB."
        )
        if free <= model.download:
            print("Insufficient disk for a fresh download here. Use another drive.")
        print("Allow additional space for packages, caches and temporary files.")
    if args.gpu or args.imports:
        dependencies()
    if args.gpu:
        gpu(cache, model.packed)
    else:
        print("No GPU test requested. Use --gpu to check a local NVIDIA environment.")


if __name__ == "__main__":
    try:
        main()
    except (
        ArithmeticError,
        AssertionError,
        AttributeError,
        ImportError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        reason = str(error).splitlines()
        print(
            f"Check stopped ({type(error).__name__}) {reason[0][:300] if reason else ''}",
            file=sys.stderr,
        )
        sys.exit(1)
