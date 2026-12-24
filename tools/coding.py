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
INK = "unsloth/Inkling-2-Mini-GGUF"


def gsq(files, quant):
    """The benchmark's launcher links the separate BF16 table as file two."""
    stem = f"Qwen4-35B-A3B-GSQ-RCO-{quant}"
    parts = []
    for path in (stem + "-00001-of-00002.gguf", "ngram/Qwen4-35B-A3B-ngram-BF16.gguf"):
        entry = files[path]
        sha = entry["lfs"]["sha256"]
        if not re.fullmatch("[a-f0-9]{64}", sha) or not 0 < entry["size"] < 2**40:
            raise ValueError(f"Unverified file {path}")
        parts.append({"path": path, "bytes": entry["size"], "sha256": sha})
    parts[1]["local_name"] = stem + "-00002-of-00002.gguf"
    return {"quant": quant, "files": parts}


def selected():
    with SOURCES.open() as stream:
        for record in csv.DictReader(stream, delimiter="\t"):
            quants = record.pop("quants").split()
            files = {f["rfilename"]: f for f in manifest(record)}
            options = {v["quant"]: v for v in variants(files.values())}
            for quant in quants:
                if not re.fullmatch("[A-Z0-9_-]+", quant):
                    raise ValueError("Invalid quantization")
                repo = record["repo"]
                build = gsq(files, quant) if repo == GSQ else options[quant]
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
    if len({(r["repo"], v["quant"]) for r, v in jobs}) != 62 or len(jobs) != 62:
        raise ValueError("Unexpected coverage for the 24 December snapshot")
    for item in jobs:
        label, status = profile(item)
        if status.startswith("ERROR"):
            raise ValueError(f"{label} {status}")
        print(label, status, flush=True)
    index, rows = build_catalog(jobs)
    if len(rows) != 62 * 24:
        raise ValueError("Incomplete memory grid")
    index["snapshot"] = "2026-12-24"
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(index, allow_nan=False, separators=(",", ":")) + "\n")
    print(hashlib.sha256(OUTPUT.read_bytes()).hexdigest(), OUTPUT.name)


if __name__ == "__main__":
    main()
