"""Follow-up comparison of the two Q8 answers. Only public row numbers leave the private directory."""

import argparse
import hashlib
import json
from pathlib import Path

from results import VARIANTS, answers, flag, read


def compare(folder):
    table = folder / "chartqa.csv"
    rows = read(table)
    answers(rows)
    changed = []
    signature = None
    ids = sorted({int(row["row"]) for row in rows})
    by_id = {(int(r["row"]), r["variant"]): r for r in rows}
    for i in ids:
        output = {}
        for variant in VARIANTS:
            source = folder / f"{variant}-{i}.json"
            result = json.loads(source.read_text())
            if signature is None:
                signature = result["signature"]
            if (
                result["signature"] != signature
                or result["variant"] != variant
                or result["row"] != i
            ):
                raise ValueError("Unexpected checkpoint")
            row = by_id[i, variant]
            if result["image_sha256"] != row["image_sha256"]:
                raise ValueError("Image mismatch")
            output[variant] = result["answer"].strip().lower()
            if (output[variant] == output["bf16"]) != flag(row["matches_bf16"]):
                raise ValueError("Agreement check failed")
        if output["standard"] != output["padded"]:
            changed.append(i)
    return {
        "chartqa_sha256": hashlib.sha256(table.read_bytes()).hexdigest(),
        "questions": len(ids),
        "different_q8_rows": changed,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", type=Path, help="Local checkpoint folder from chartqa.py"
    )
    print(json.dumps(compare(parser.parse_args().folder), indent=2))
