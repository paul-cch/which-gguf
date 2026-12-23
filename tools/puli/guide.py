"""Rebuild the Puli CPU guide from the published CSV and JSON files."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
GUIDE = ROOT / "docs" / "loyal-puli-30b"
CASES = ("addition", "copy", "capital", "spanish", "quantity", "field", "color", "sort")


def read_table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def measurements():
    cpu = json.loads((DATA / "puli-cpu.json").read_bytes())
    gguf = json.loads((DATA / "puli-gguf.json").read_bytes())
    rows = read_table(DATA / "puli-comparisons.csv")
    if len(rows) != len(CASES) * 4 or rows[:24] != read_table(DATA / "puli-cpu.csv"):
        raise ValueError("Incomplete or changed CPU checks")
    if (cpu["stage"], gguf["stage"]) != ("passed", "passed") or not gguf["chat"][
        "answer_matches"
    ]:
        raise ValueError("Missing CLI confirmation")
    if gguf["source_revision"] != cpu["source_revision"]:
        raise ValueError("Mismatched source revisions")
    peaks, matches = {}, {}
    for layout in ("original", "mapped", "precise", "gguf"):
        run = gguf["probes"] if layout == "gguf" else cpu["probes"][layout]
        section = [r for r in rows if r["engine"] == layout]
        if tuple(r["case"] for r in section) != CASES:
            raise ValueError(f"{layout} is missing one or more cases")
        for r, ref in zip(section, rows[:8], strict=True):
            if (r["prompt_sha256"], r["prompt_tokens"]) != (
                ref["prompt_sha256"],
                ref["prompt_tokens"],
            ):
                raise ValueError("The tokenized inputs differ")
            if r["matched"] not in ("0", "1"):
                raise ValueError("Bad comparison flag")
        peaks[layout] = run["peak_rss_kib"]
        matches[layout] = {r["case"]: r["matched"] == "1" for r in section}
        if sum(matches[layout].values()) != run["correct"] or run["questions"] != len(
            CASES
        ):
            raise ValueError("The scores disagree with the CSV")
    plans = {k: {} for k in ("f16", "q8_0", "q4_0")}
    for row in read_table(DATA / "puli-memory.csv"):
        plan = plans[row["kv_type"]]
        context = int(row["context_tokens"])
        size = int(row["total_bytes"])
        if context in plan or size != sum(
            int(row[k + "_bytes"]) for k in ("model", "context", "compute")
        ):
            raise ValueError("Unexpected buffer estimate")
        plan[context] = size
    if not all(sorted(p) == [2**i for i in range(11, 18)] for p in plans.values()):
        raise ValueError("Missing context or cache settings")
    return {
        "credits": [cpu["original_credit"], cpu["credit"], gguf["credit"]],
        "source_revision": cpu["source_revision"],
        "llama_cpp": gguf["llama_cpp"],
        "gguf_sha256": gguf["model_sha256"],
        "peak_rss_kib": peaks,
        "matches": matches,
        "plans": plans,
        "unit": "Model, compute and context buffers in bytes. Single CPU sequence, Flash Attention, 512 batch tokens, 128 microbatch tokens.",
        "inputs": {
            name: hashlib.sha256((DATA / name).read_bytes()).hexdigest()
            for name in (
                "puli-cpu.csv",
                "puli-cpu.json",
                "puli-gguf.json",
                "puli-comparisons.csv",
                "puli-memory.csv",
            )
        },
    }


if __name__ == "__main__":
    data = measurements()
    print(*data["credits"], sep="\n")
    (GUIDE / "results.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    )
