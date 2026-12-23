"""Run Nano's real image encoder with only a temporary header for the text side."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from collect import WORK, fetch_header, prepare

REPO = "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF"
REVISION = "230bd63684ec5070de38c6feecec8ce2767de429"
HEADER = "f9ffc3ef2513cba3e7da66060899e1a1a0140006fd9f677aaae5dbb80b69e778"
BASE = "6bbdcc3e5c69bc909d19fbd9f7eaaf35096018354398ec723198d932b0b1087b"
Q8 = "8684b6ce25ab0206fb4fdcf61d491ad9ae9d685c5f0282b580aee67778061345"
FILES = {"cal": "BF16", "bf16": "BF16", "q8": "Q8", "fit": "fit"}


def text_header():
    catalog = json.loads((HERE.parents[1] / "docs/catalog.json").read_bytes())
    (source,) = [
        s for s in catalog["sources"] if s["repo"] == REPO and s["revision"] == REVISION
    ]
    (variant,) = [v for v in source["variants"] if v["quant"] == "UD-IQ2_XXS"]
    (part,) = variant["files"]
    (WORK / "headers").mkdir(exist_ok=True)
    file = fetch_header(source, part)
    if (
        file.stat().st_size != 19_272_320
        or hashlib.sha256(file.read_bytes()).hexdigest() != HEADER
    ):
        raise ValueError("Unexpected text header")
    return source, variant


def run(key, root, samples):
    calibrate = key == "cal"
    if calibrate:
        images = sorted(samples.glob("cal-*.rgb"))
    else:
        images = sorted(samples.glob("test-*.rgb")) + sorted(
            (root / "charts").glob("chart-*.rgb")
        )
    if len(images) != (8 if calibrate else 28):
        raise ValueError("Incomplete image inputs")
    path = root / (FILES[key] + ".gguf")
    if key != "fit":
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != (
                Q8 if key == "q8" else BASE
            ):
                raise ValueError(f"Different {path.name}")
    dest = root / ("means.tsv" if calibrate else f"{key}.features")
    if dest.exists():
        raise FileExistsError(dest)
    source, variant = text_header()
    with tempfile.TemporaryDirectory(dir=root) as folder:
        # llama.cpp opens the directory of tensors with allocation disabled.
        # Only the projector in 'path' contains real weights.
        text = prepare(source, variant, Path(folder))
        args = [
            root / "activations",
            text,
            path,
            "256",
            "moments" if calibrate else "features",
            dest,
            *images,
        ]
        with (root / f"{key}.txt").open("x") as stream:
            subprocess.run(args, stdout=stream, check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("key", choices=FILES)
    cli.add_argument("--folder", type=Path, default=WORK / "nemo")
    cli.add_argument("--samples", type=Path, default=WORK / "nemo/samples")
    opts = cli.parse_args()
    run(opts.key, opts.folder, opts.samples)
