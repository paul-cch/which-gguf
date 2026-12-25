"""Read the four verified private score directories. Export correctness only."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ple_quality as study


def verdicts(root, csv):
    _, labels = study.wino.prepare(csv.read_bytes())
    reports = {}
    out = {}
    for table in study.NAMES:
        args = argparse.Namespace(
            out=root / table, csv=csv, table=table, check=True, resume=False
        )
        with contextlib.redirect_stdout(io.StringIO()):
            summary, choices = study.run(args)
        reports[table] = summary, choices
        out[table] = "".join(
            "1" if (1 if choices[i][3] >= 0 else 2) == label else "0"
            for i, label in enumerate(labels)
        )
        study.require(
            len(out[table]) == 1267
            and out[table].count("1") == summary["overall"]["correct"],
            "Different number correct",
        )
    expected = json.loads((root / "comparisons.json").read_bytes())
    study.require(study.combine(reports, labels) == expected, "Different comparison")
    return {
        "schema": 1,
        "report_sha256": study.digest(root / "comparisons.json"),
        "rows": out,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    doc = verdicts(args.private, args.csv)
    with args.out.open("x") as file:
        json.dump(doc, file, sort_keys=True, separators=(",", ":"), allow_nan=False)
        file.write("\n")
    print(study.digest(args.out))


if __name__ == "__main__":
    main()
