"""Replay a recognized template with a local native llama.cpp bridge."""

from __future__ import annotations

import argparse
import gzip
import json
import subprocess
from pathlib import Path

from report import DORY, HERE, catalog, compact, read, result, sha


def replay(executable, template, runtime):
    with template.open("rb") as file:
        raw = file.read(98305)
    key = sha(raw)
    index, _ = catalog()
    if key not in index or (runtime == "dory" and key != DORY):
        raise ValueError("Choose an original Jinja template recorded for this runtime")
    inputs = read("cases.json")
    with gzip.open(HERE / "native.jsonl.gz", "rt", encoding="utf-8") as file:
        reference = [json.loads(line) for line in file]
    versions = {"original": raw}
    spec = index[key]
    if spec["override"]:
        old, new = read("changes.json")[spec["rule"]]
        alternative = raw.replace(old.encode(), new.encode(), 1)
        if sha(alternative) != spec["override"]:
            raise ValueError("Unexpected override hash")
        versions["override"] = alternative

    for version, data in versions.items():
        expected = [
            r
            for r in reference
            if r["runtime"] == runtime and r["template"] == sha(data)
        ]
        if len(expected) != 2 * len(inputs):
            raise ValueError("Incomplete recorded sample")
        payload = []
        for row in expected:
            body = inputs[row["case"]]
            request = {
                **body,
                "chat_template_kwargs": {"enable_thinking": row["thinking"]},
            }
            payload.append(compact({"template": data.decode(), "body": request}) + "\n")
        process = subprocess.run(
            [executable.resolve()],
            input="".join(payload).encode(),
            stdout=subprocess.PIPE,
            timeout=60,
            check=True,
        )
        passed = 0
        for line, row in zip(process.stdout.splitlines(), expected, strict=True):
            current = json.loads(line)
            status = result(inputs[row["case"]], current["calls"])
            fields = {k: row[k] for k in ("format", "rendered", "prefix", "calls")}
            if current != fields or status != row["outcome"]:
                raise ValueError(f"{version} changed on {row['case']}")
            passed += status == "same"
        print(
            version,
            sha(data),
            f"{len(expected)} outputs match, {passed} preserve the call across both modes",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "executable", type=Path, help="Local bridge produced by build-native.sh"
    )
    parser.add_argument("template", type=Path, help="A recognized original .jinja file")
    parser.add_argument("--runtime", choices=["main", "dory"], default="main")
    args = parser.parse_args()
    replay(args.executable, args.template, args.runtime)


if __name__ == "__main__":
    main()
