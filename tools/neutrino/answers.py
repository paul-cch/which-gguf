"""Recheck the answer hashes from two Neutrino-2 runs by case.

No network, weights or external packages. Powered by Neutrino, Fermion Research.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from direct import EXTRA
from smoke import EXAMPLES, HEADER, SERVER, require


def read(path):
    return json.loads(path.read_bytes())


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def classify(row, expected):
    sha = row["trimmed_answer_sha256"]
    if sha == digest(expected):
        value = "exact"
    elif sha == digest(expected + "<|end_message|>"):
        value = "extra marker"
    elif sha == digest(""):
        value = "empty"
    else:
        value = "other"
    require(row["nonempty"] is (value != "empty"), "inconsistent content")
    require(row["exact"] is (value == "exact"), "inconsistent match")
    return value


def compare(before, after):
    reference = read(Path(__file__).with_name("references.json"))["cases"]
    for doc, flags in ((before, SERVER), (after, SERVER + EXTRA)):
        require(doc["header_sha256"] == HEADER, "unexpected model header")
        require(doc["template_and_ids_match"] is True, "prompt mismatch")
        require(doc["flags"] == flags, "unexpected llama-server flags")
        require(len(doc["results"]) == len(EXAMPLES), "incomplete run")
        require(
            doc["stream_matches_direct"]
            is (
                doc["results"][0]["trimmed_answer_sha256"]
                == doc["results"][-1]["trimmed_answer_sha256"]
            ),
            "inconsistent stream comparison",
        )
    for (name, _, expected), a, b in zip(
        EXAMPLES, before["results"], after["results"], strict=True
    ):
        for row in (a, b):
            require(row["case"] == name, "case order")
            require(row["stream"] is (name == "stream"), "stream flag")
            require(row["prompt_tokens"] == reference[name]["tokens"], "prompt length")
            require(0 < row["output_tokens"] <= 12, "invalid usage")
        yield name, classify(a, expected), classify(b, expected)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("before", type=Path)
    cli.add_argument("after", type=Path)
    args = cli.parse_args()
    print("Neutrino-2 by Fermion Research. Exact string checks on trimmed replies.")
    print("Powered by Neutrino, Fermion Research")
    rows = list(compare(read(args.before), read(args.after)))
    print(f"{'case':10} {'before':14} after")
    for name, old, new in rows:
        print(f"{name:10} {old:14} {new}")
