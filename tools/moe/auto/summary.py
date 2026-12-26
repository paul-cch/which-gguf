"""Write one allocation row per tested GGUF. Preserve an empty cell for untested settings."""

import argparse
import csv
import json
from pathlib import Path

MIB = 2**20
POOLS = ("device", "host")
PARTS = ("model", "context", "compute")


def check(ok, what):
    if not ok:
        raise ValueError(what)


def values(matrix, prefix, unit):
    check(
        len(matrix) == 2 and all(len(row) == 3 for row in matrix),
        "Unexpected memory breakdown",
    )
    return {
        f"{prefix}_{name}_{item}_{unit}": value
        for name, row in zip(POOLS, matrix, strict=True)
        for item, value in zip(PARTS, row, strict=True)
    }


def bytes_matrix(stage):
    check(
        [r["kind"] for r in stage["rows"]] == ["device", "host"],
        "Check device and host order",
    )
    return [[r[k] for k in PARTS] for r in stage["rows"]]


def printed(matrix):
    return [[v // MIB for v in group] for group in matrix]


def report(file, other):
    data = json.loads(file.read_bytes())
    check("error" not in data, f"Unresolved trial {file.name}")
    probe = data["probe"]
    check(
        probe["software"] and probe["context_tokens"] == 8192,
        "Expected an 8K software run",
    )
    start, final = probe["before"], probe["after"]
    check(
        start["cpu_moe"] and final["cpu_moe"] and start["cache_bytes"] == 0,
        "Check placement",
    )
    check(
        start["ubatch"] == 512 and final["batch"] == start["batch"] == 2048,
        "Check batch settings",
    )
    check(final["load_mode"] == start["load_mode"] == "auto", "Check loading mode")
    raw = bytes_matrix(start)
    chosen = bytes_matrix(final)
    flag = data["standalone_auto_flag_mib"]
    check(
        flag == printed(raw),
        "The standalone auto-flag result differed from the initial plan",
    )
    hit = probe["status"] == "picked"
    size = final["cache_bytes"]
    check(
        hit == (size > 0) == other.is_file(), "Missing or unexpected rounding control"
    )
    if hit:
        replay = json.loads(other.read_bytes())
        check(
            data["build"] == replay["build"] and replay["budget_bytes"] == size,
            "Wrong rounding control",
        )
        check(replay["selected_bytes"] == chosen, "Full-budget replay failed")
        rounded = replay["rounded_bytes"]
        manual = data["standalone_explicit_mib"]
        check(printed(rounded) == manual, "Whole-MiB replay failed")
    else:
        check(probe["status"] == "no_room" and raw == chosen, "Unexpected skipped plan")
        rounded = manual = [[None] * 3 for _ in POOLS]
    return {
        "build": data["build"],
        "revision": data["revision"],
        "architecture": data["arch"],
        "status": probe["status"],
        "fixed_ubatch": data["fixed_ubatch"],
        "after_ubatch": final["ubatch"],
        "before_free_mib": start["rows"][0]["free_mib"],
        "after_free_mib": final["rows"][0]["free_mib"],
        "request_bytes": size if hit else None,
        "printed_mib": size // MIB if hit else None,
        "context_delta_bytes": chosen[0][1] - rounded[0][1] if hit else None,
        "changed_bytes": int(chosen != rounded) if hit else None,
        "changed_printed_mib": int(printed(chosen) != manual) if hit else None,
        **values(raw, "before", "bytes"),
        **values(chosen, "after", "bytes"),
        **values(flag, "flag", "mib"),
        **values(rounded, "rounded", "bytes"),
        **values(manual, "manual", "mib"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("results", "controls", "csv"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    pattern = "[0-9][0-9][0-9][0-9].json"
    rows = [
        report(path, args.controls / path.name)
        for path in sorted(args.results.glob(pattern))
    ]
    check(
        rows and len(rows) == len({r["build"] for r in rows}),
        "Missing or duplicate build",
    )
    counted = [r for r in rows if r["status"] == "picked"]
    check(
        len(counted) == len(list(args.controls.glob(pattern))),
        "Unexpected control count",
    )
    with args.csv.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(
        len(rows),
        "initial plans matched the standalone flag",
        len(counted),
        "cache requests",
    )
    print(
        sum(r["changed_bytes"] for r in counted),
        "differences in bytes",
        sum(r["changed_printed_mib"] for r in counted),
        "visible at whole MiB",
    )


if __name__ == "__main__":
    main()
