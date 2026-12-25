"""Check eight short requests to the local Neutrino-2 server or read a report.

Start the package with THREADS=2 CTX=2048 ./neutrino --server first.
Only the supplied test questions are sent, to 127.0.0.1:8080.
Powered by Neutrino, Fermion Research.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import smoke
from prompts import CREDIT, EXAMPLES

require = smoke.require


def local(port, route, payload=None):
    if port != 8080:
        raise ValueError("Use the local launcher on port 8080")
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=2400)
    try:
        if payload is None:
            client.request("GET", route)
        else:
            client.request(
                "POST", route, json.dumps(payload), {"Content-Type": "application/json"}
            )
        res = client.getresponse()
        require(res.status == 200, f"{route} returned HTTP {res.status}")
        raw = res.read(2**20)
        require(len(raw) < 2**20, "oversize response")
        if payload and payload.get("stream"):
            return smoke.parse_stream(raw)
        return json.loads(raw)
    finally:
        client.close()


def summarize(rows):
    refs = json.loads((HERE.parent / "references.json").read_bytes())["cases"]
    for row, (key, _, expected) in zip(rows, EXAMPLES, strict=True):
        match = row["trimmed_answer_sha256"]
        require(
            row["case"] == key
            and row["stream"] is (key == "stream")
            and row["prompt_tokens"] == refs[key]["tokens"]
            and row["nonempty"] is True
            and 1 <= row["output_tokens"] <= 12
            and (
                row["finish"] == "stop"
                or (row["finish"] == "length" and row["output_tokens"] == 12)
            ),
            f"Missing or incomplete result for {key}",
        )
        require(
            re.fullmatch("[a-f0-9]{64}", match)
            and row["exact"]
            is (match == hashlib.sha256(expected.encode()).hexdigest()),
            f"Answer digest and exact-match flag differ for {key}",
        )
    return {
        "checked": len(rows),
        "exact": sum(r["exact"] for r in rows),
        "reached_limit": [r["case"] for r in rows if r["finish"] == "length"],
        "stream_matches_direct": rows[0]["trimmed_answer_sha256"]
        == rows[-1]["trimmed_answer_sha256"],
    }


def run():
    smoke.request = local
    require(local(8080, "/health").get("status") == "ok", "health check failed")
    ref = smoke.check_inputs(8080)
    rows = []
    for key, turns, expected in EXAMPLES:
        row = smoke.complete(8080, key, turns, expected, ref[key])
        row.pop("seconds")
        rows.append(row)
        print(key, row["finish"], row["output_tokens"], row["exact"], flush=True)
    return {
        "credit": CREDIT,
        "model": "Neutrino-2 by Fermion Research",
        "template_and_ids_match": True,
        "results": rows,
        "summary": summarize(rows),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--test-local", type=Path, help="new report to write")
    group.add_argument("--check", type=Path, help="check an existing report offline")
    a = cli.parse_args()
    print(CREDIT)
    if a.check is not None:
        record = json.loads(a.check.read_bytes())
        require(
            record["credit"] == CREDIT
            and record["template_and_ids_match"] is True
            and record["summary"] == summarize(record["results"]),
            "Unexpected summary or prompt mismatch",
        )
    else:
        require(not a.test_local.exists(), "Use a new report file")
        record = run()
        with a.test_local.open("x") as f:
            json.dump(record, f, indent=2, allow_nan=False)
            f.write("\n")
    print(record["summary"])
