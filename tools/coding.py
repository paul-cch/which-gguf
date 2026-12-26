"""Plan the llama.cpp builds listed by OpenEvals without copying their benchmark data."""

from __future__ import annotations

import csv
import hashlib
import json
import re

from collect import ROOT, WORK, manifest, profile, variants
from export import build_catalog

SOURCES = ROOT / "data/coding-sources.tsv"
OUTPUT = ROOT / "docs/coding-models/plans.json"
GSQ = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
DEEPSEEK = "ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF"
ENGRAM = "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf"
ORA = "oracomputing/Qwen4-35B-A3B-Ora-GGUF"
INK = "unsloth/Inkling-2-Mini-GGUF"


def checked_file(files, path):
    entry = files[path]
    sha = entry["lfs"]["sha256"]
    if not re.fullmatch("[a-f0-9]{64}", sha) or not 0 < entry["size"] < 2**40:
        raise ValueError(f"Unverified file {path}")
    return {"path": path, "bytes": entry["size"], "sha256": sha}


def gsq(files, quant):
    """The benchmark's launcher links the separate BF16 table as file two."""
    stem = f"Qwen4-35B-A3B-GSQ-RCO-{quant}"
    names = (stem + "-00001-of-00002.gguf", "ngram/Qwen4-35B-A3B-ngram-BF16.gguf")
    parts = [checked_file(files, path) for path in names]
    parts[1]["local_name"] = stem + "-00002-of-00002.gguf"
    return {"quant": quant, "files": parts}


def deepseek(files, quant):
    """Five numbered shards and one shared IQ4_NL table, as in OpenEvals."""
    stem = f"DeepSeek-V4.1-Flash-1214-GSQ-RCO-{quant}"
    names = [f"{stem}-{i:05d}-of-00005.gguf" for i in range(1, 6)]
    parts = [checked_file(files, path) for path in [*names, ENGRAM]]
    return {"quant": quant, "files": parts, "ple": ENGRAM}


def selected():
    with SOURCES.open() as stream:
        for record in csv.DictReader(stream, delimiter="\t"):
            quants = record.pop("quants").split()
            files = {f["rfilename"]: f for f in manifest(record)}
            options = {v["quant"]: v for v in variants(files.values())}
            for quant in quants:
                if record["repo"] == ORA and quant == "2.6bpw":
                    # Ora gives its two-part Qwen4 build a bit-rate label.
                    stem = "Qwen4-35B-A3B-Ora-2.6bpw"
                    parts = [
                        checked_file(files, f"{stem}-{i:05d}-of-00002.gguf") for i in (1, 2)
                    ]
                    yield record, {"quant": quant, "files": parts}
                    continue
                if not re.fullmatch("[A-Z0-9_-]+", quant):
                    raise ValueError("Invalid quantization")
                repo = record["repo"]
                if repo == GSQ:
                    build = gsq(files, quant)
                elif repo == DEEPSEEK:
                    build = deepseek(files, quant)
                else:
                    build = options[quant]
                if repo == INK:
                    # OpenEvals uses the renamed Mainline_Support copy.
                    (part,) = build["files"]
                    alternate = "Mainline_Support/" + part["path"] + "_file"
                    if files[alternate]["lfs"]["sha256"] != part["sha256"]:
                        raise ValueError("Inkling mainline copy differs")
                if (
                    repo == "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF"
                    and quant == "IQ2_XXS_S"
                ):
                    # The leaderboard calls this build “GSQ-RCO IQ2_XXS_S”.
                    (part,) = build["files"]
                    if (
                        part["path"]
                        != "Muse-Glimmer-1.5-30B-Uncensored-GSQ-RCO-7950M-IQ2_XXS_S.gguf"
                    ):
                        raise ValueError("Check the GSQ-RCO file name")
                yield record, build


def main():
    for folder in ("inventory", "headers", "plans"):
        (WORK / folder).mkdir(exist_ok=True, parents=True)
    jobs = list(selected())
    if len({(r["repo"], v["quant"]) for r, v in jobs}) != 74 or len(jobs) != 74:
        raise ValueError("Unexpected coverage for the 26 December snapshot")
    for item in jobs:
        label, status = profile(item)
        if status.startswith("ERROR"):
            raise ValueError(f"{label} {status}")
        print(label, status, flush=True)
    index, rows = build_catalog(jobs)
    if len(rows) != 74 * 24:
        raise ValueError("Incomplete memory grid")
    index["snapshot"] = "2026-12-26"
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(index, allow_nan=False, separators=(",", ":")) + "\n")
    print(hashlib.sha256(OUTPUT.read_bytes()).hexdigest(), OUTPUT.name)


if __name__ == "__main__":
    main()
