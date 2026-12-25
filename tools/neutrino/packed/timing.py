"""Verify the four-thread Neutrino-2 CPU comparison and export all timed steps.

Powered by Neutrino, Fermion Research.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare  # noqa: E402

DATA = HERE.parents[2] / "data/neutrino-2/packed/timing"
REPORT = "56b45169f111a5debcc9e396b6c5e8c505b408807a8fd643a767ef9f9944a7e6"


def timing():
    """Recompute all digests, next-token comparisons and timing summaries."""
    summary = (DATA / "summary.json").read_bytes()
    if hashlib.sha256(summary).hexdigest() != REPORT:
        raise ValueError("Check the original summary")
    report = compare.summary(DATA)
    if report != json.loads(summary):
        raise ValueError("The score or timing reports changed")
    if (report["threads"], report["unique_prompts"], report["paired_steps"]) != (
        4,
        8,
        202,
    ):
        raise ValueError("Unexpected coverage")
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(
        [
            "pair",
            "order",
            "build",
            "prompt_tokens",
            "prediction",
            "phase",
            "elapsed_seconds",
            "cpu_seconds",
            "peak_child_rss_kib",
        ]
    )
    plots = []
    for i, order in enumerate(compare.ORDERS[1:], 1):
        plots.append({"first": order[0]})
        for j, engine in enumerate(order, 1):
            filename = f"{2 * i + j:02d}-{engine}-time.json"
            run = compare.read(DATA / filename)
            moon = run["cases"][-1]
            steps = moon["predictions"]
            if (
                moon["case"] != "moon"
                or len(steps) != 32
                or moon["prompt_tokens"] != 52
            ):
                raise ValueError("Unexpected time sample")
            plots[-1][engine] = [p["elapsed"] for p in steps]
            for n, step in enumerate(steps, 1):
                writer.writerow(
                    [
                        i,
                        j,
                        engine,
                        moon["prompt_tokens"],
                        n,
                        "decode" if n > 1 else "prefill",
                        step["elapsed"],
                        step["cpu"],
                        run["peak_linux_child_rss_kib"],
                    ]
                )
    return plots, stream.getvalue().encode()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true", help="Regenerate steps.csv")
    args = cli.parse_args()
    pairs, contents = timing()
    path = DATA / "steps.csv"
    if args.write:
        path.write_bytes(contents)
    if contents != path.read_bytes():
        raise ValueError("steps.csv changed")
    print("Powered by Neutrino, Fermion Research")
    print(f"{len(pairs)} timed pairs, {len(contents.splitlines()) - 1} timed steps")
