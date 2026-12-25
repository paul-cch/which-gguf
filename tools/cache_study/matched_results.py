"""Verify the paired KV studies. Export aggregates, never text or token traces."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

if __package__:
    from . import large_results as memory
    from . import uniform
else:
    import large_results as memory
    import uniform

m = uniform.m
require = m.require
DATA = memory.DATA
PAGE = DATA.parent / "docs" / "kv-precision"
LAYOUT = DATA / "matched-layouts.json"
BASE = DATA / "matched-report.json"
FOLLOWUP = {
    "qwen4": DATA / "uniform-report.json",
    "glimmer": DATA / "uniform-glimmer-report.json",
}
KEY = ("model", "context_tokens", "key_type", "value_type")
COUNTS = ("predictions", "correct", "changed", "gained", "lost")
SCORES = (*COUNTS, "ppl", "ratio_to_f16")
F16, Q8, Q4 = memory.mixed.TYPES
TYPES = (Q8, Q4)


def digest(doc):
    return hashlib.sha256(memory.canonical(doc)).hexdigest()


def is_sha(value):
    return isinstance(value, str) and bool(re.fullmatch("[a-f0-9]{64}", value))


def layouts(raw):
    models = m.large.SPEC["models"]
    require(raw["llama"] == memory.mixed.REV, "Different runtime")
    require(
        raw["swa_full"] is True and raw["compact_swa_full"] is False,
        "Different sliding-window policy",
    )
    require(set(raw["models"]) == set(models), "Unexpected model list")
    result = {}
    for model, spec in models.items():
        item = raw["models"][model]
        require(item["header_sha256"] == spec["header_sha256"], "Unexpected header")
        pages = item["context_bytes"]
        compact = item["compact_context_bytes"]
        require(set(pages) == set(map(str, m.SIZES)), "Unexpected windows")
        require(set(pages) == set(compact), "Missing compact plans")
        require(pages[str(m.SIZES[0])] == spec["context_bytes"], "Different 2K plan")
        for size in m.SIZES:
            full = memory.layout({"context_bytes": pages[str(size)]})
            cli = memory.layout({"context_bytes": compact[str(size)]})
            for key, values in full.items():
                if model == "glimmer" and size == 16384:
                    # 13 full layers, 39 with 2048 + 128 positions padded to 2304.
                    short = result[model, 2048][key]
                    require(
                        values["kv_bytes"] == short["kv_bytes"] * 8
                        and cli[key]["kv_bytes"] * (52 * size)
                        == values["kv_bytes"] * (13 * size + 39 * 2304)
                        and cli[key]["rotation_bytes"]
                        == values["rotation_bytes"]
                        == short["rotation_bytes"]
                        and cli[key]["recurrent_bytes"]
                        == values["recurrent_bytes"]
                        == 0,
                        "Glimmer sliding-window mismatch",
                    )
                else:
                    require(cli[key] == values, "Unexpected sliding-window difference")
                values["compact_context_bytes"] = cli[key]["context_bytes"]
            result[model, size] = full
    return result


def same(a, b):
    return math.isfinite(a) and math.isclose(a, b, rel_tol=1e-12)


def check_run(run, sizes):
    require(
        set(run)
        == {
            *KEY,
            "ppl",
            "predictions",
            "seconds",
            "exit",
            "stop",
            "status",
            "log_sha256",
            "records_sha256",
            "buffers_mib",
            "peak_kib",
            "vocab",
        },
        "Unexpected measurement fields",
    )
    require(
        run["status"] == "ok"
        and run["exit"] == 0
        and not run["stop"]
        and run["predictions"] == m.COUNT
        and run["vocab"] > 1
        and run["peak_kib"] > 0
        and 0 < run["seconds"] < math.inf
        and all(is_sha(run[field]) for field in ("log_sha256", "records_sha256")),
        "Incomplete measurement",
    )
    buffers = run["buffers_mib"]
    require(
        set(buffers) == {"KV", "rotation", "RS"} and buffers["KV"], "Missing buffers"
    )
    for group, field in (
        ("KV", "kv_bytes"),
        ("rotation", "rotation_bytes"),
        ("RS", "recurrent_bytes"),
    ):
        values = buffers[group]
        require(all(0 <= v < math.inf for v in values), "Invalid buffer size")
        require(
            abs(math.fsum(values) - sizes[field] / 2**20) <= len(values) * 0.005001,
            "Inconsistent runtime allocation for " + group,
        )


def verify_setting(total, ref):
    """Check that the pooled score is the geometric mean of equal-sized passages."""
    require(
        set(total) == {*KEY, *SCORES, "passages"}
        and len(total["passages"]) == m.PASSAGES,
        "Unexpected summary fields or passage count",
    )
    for i, (row, base) in enumerate(
        zip([total, *total["passages"]], [ref, *ref["passages"]], strict=True)
    ):
        if i:
            require(set(row) == set(SCORES), "Unexpected passage fields")
        n = m.TAIL - 1 if i else m.COUNT
        require(
            row["predictions"] == n
            and all(type(row[c]) is int and 0 <= row[c] <= n for c in COUNTS),
            "Invalid count",
        )
        require(
            1 <= row["ppl"] < math.inf
            and same(row["ratio_to_f16"], row["ppl"] / base["ppl"]),
            "Bad F16 reference",
        )
        gain, loss = row["gained"], row["lost"]
        require(
            row["correct"] == base["correct"] + gain - loss
            and gain + loss <= row["changed"]
            and gain <= n - base["correct"]
            and loss <= base["correct"]
            and row["changed"] - loss <= n - base["correct"],
            "Inconsistent changes from F16",
        )
        if total is ref:
            require(row["changed"] == 0, "F16 compared to itself")
    for field in COUNTS:
        require(
            total[field] == sum(s[field] for s in total["passages"]),
            "Wrong pooled counts",
        )
    log_mean = math.fsum(math.log(s["ppl"]) for s in total["passages"]) / m.PASSAGES
    require(same(total["ppl"], math.exp(log_mean)), "Wrong pooled perplexity")


def verify_ratios(index, reported, more=None):
    """Reconstruct each comparison from a single model and one set of target positions."""
    expected = {}
    for model in (more,) if more else m.MODELS:
        for i in range(m.PASSAGES + 1):
            for cache in TYPES if more else (None,):
                pair = ((cache, cache), (F16, F16)) if more else ((Q8, Q4), (Q4, Q8))
                relative = []
                for n in m.SIZES:
                    first, second = [index[model, n, k, v] for k, v in pair]
                    if i:
                        first, second = [s["passages"][i - 1] for s in (first, second)]
                    relative.append(first["ppl"] / second["ppl"])
                expected[model, i or None, cache] = (
                    *relative,
                    relative[1] / relative[0],
                )
    for row in reported:
        key = (row["model"], row["passage"], row.get("cache"))
        require(
            set(row)
            == (
                {"model", "passage", "short", "long", "ratio"}
                | ({"cache"} if more else set())
            )
            and key in expected,
            "Unexpected comparison",
        )
        require(
            all(
                same(row[f], value)
                for f, value in zip(
                    ("short", "long", "ratio"), expected.pop(key), strict=True
                )
            ),
            "Inconsistent matched ratios",
        )
    require(not expected, "Missing comparison")


def export(base, more, plans):
    require(is_sha(base["binary_sha256"]), "Missing binary identity")
    expected = dict(**m.setup(), binary_sha256=base["binary_sha256"])
    require(set(more) == set(m.MODELS), "Expected one uniform run per model")
    inputs = [(base, expected, "swaps", None)]
    for model in m.MODELS:
        follow = {
            "schema": 1,
            "runner_sha256": m.digest(Path(uniform.__file__)),
            "reference_sha256": digest(base),
            "reference_runner_sha256": expected["runner_sha256"],
            "binary_sha256": base["binary_sha256"],
            "tests": [[model, n, fmt, fmt] for n in m.SIZES for fmt in TYPES],
        }
        inputs.append((more[model], follow, "comparisons", model))
    size_index = layouts(plans)
    index = {}
    records = []
    summaries = []
    for doc, spec, comparison, follow_model in inputs:
        require(
            {
                k: v
                for k, v in doc.items()
                if k not in ("results", "settings", "omitted", comparison)
            }
            == spec,
            "Different protocol, input, binary or reference",
        )
        require(doc["omitted"] == [], "Incomplete grid")
        settings = {tuple(row[f] for f in KEY): row for row in doc["settings"]}
        require(
            len(settings) == len(doc["settings"]) == len(spec["tests"])
            and set(settings) == set(map(tuple, spec["tests"])),
            "Missing or duplicate setting",
        )
        for case, run in zip(spec["tests"], doc["results"], strict=True):
            total = settings[tuple(case)]
            require(
                case == [run[f] for f in KEY] == [total[f] for f in KEY],
                "Unexpected case",
            )
            name, n, k, v = case
            sizes = size_index[name, n][k, v]
            check_run(run, sizes)
            require(run["ppl"] == total["ppl"], "Different measured perplexity")
            index[tuple(case)] = total
            verify_setting(total, index[name, n, F16, F16])
            model = m.large.SPEC["models"][name]
            files = model["files"]
            info = dict(
                model=name,
                repo_id=model["repo_id"],
                revision=model["revision"],
                quant=model["quant"],
                file_sha256=files[0]["sha256"],
                second_file_sha256=files[1]["sha256"] if len(files) > 1 else None,
                input_sha256=m.large.SPEC["corpus"]["sha256"],
                runtime_revision=memory.mixed.REV,
                context_tokens=n,
                key_type=k,
                value_type=v,
                threads=m.large.THREADS,
                no_repack=True,
                swa_full=True,
                **sizes,
                peak_kib=run["peak_kib"],
                seconds=run["seconds"],
                log_sha256=run["log_sha256"],
                records_sha256=run["records_sha256"],
            )
            summaries.append({**info, **{f: total[f] for f in SCORES}})
            for i, part in enumerate(total["passages"], 1):
                records.append(dict(**info, passage=i, **part))
        verify_ratios(index, doc[comparison], follow_model)
    require(
        len(index) == len(summaries) == 20
        and len(records) == 80
        and sum(r["predictions"] for r in records) == 81840,
        "Wrong number of measurements",
    )
    browser = {
        "runtime": memory.mixed.REV,
        "reference": digest(base),
        "extra": {name: digest(more[name]) for name in m.MODELS},
        "models": {
            name: {k: s[k] for k in ("repo_id", "revision", "quant", "files")}
            for name, s in m.large.SPEC["models"].items()
        },
        "settings": [
            dict(
                **index[tuple(r[f] for f in KEY)],
                **{
                    k: r[k]
                    for k in (
                        "key_bytes",
                        "value_bytes",
                        "kv_bytes",
                        "rotation_bytes",
                        "recurrent_bytes",
                        "context_bytes",
                        "compact_context_bytes",
                        "swa_full",
                        "peak_kib",
                    )
                },
            )
            for r in summaries
        ],
        "swaps": base["swaps"],
        "comparisons": [c for name in m.MODELS for c in more[name]["comparisons"]],
    }
    return records, summaries, browser


def main():
    import pyarrow as pa
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matched", type=Path, default=BASE)
    for name, path in FOLLOWUP.items():
        parser.add_argument("--uniform-" + name, type=Path, default=path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    base = json.loads(args.matched.read_bytes())
    plans = json.loads(LAYOUT.read_bytes())
    more = {
        name: json.loads(getattr(args, "uniform_" + name).read_bytes())
        for name in FOLLOWUP
    }
    records, summaries, browser = export(base, more, plans)
    pqfile = DATA / "matched_cache.parquet"
    outputs = {
        BASE: memory.canonical(base),
        **{path: memory.canonical(more[name]) for name, path in FOLLOWUP.items()},
        PAGE / "windows.csv": memory.mixed.csv_bytes(summaries),
        PAGE / "passages.csv": memory.mixed.csv_bytes(records),
        PAGE / "data.js": b"window.kvStudy = "
        + memory.canonical(browser).rstrip()
        + b";\n",
    }
    if args.write:
        for path, raw in outputs.items():
            path.write_bytes(raw)
        pq.write_table(pa.Table.from_pylist(records), pqfile, compression="zstd")
    for path, raw in outputs.items():
        require(path.read_bytes() == raw, "Unexpected bytes in " + path.name)
    require(pq.read_table(pqfile).to_pylist() == records, "Parquet mismatch")
    print(
        len(summaries),
        "settings,",
        len(records),
        "passage rows,",
        sum(x["predictions"] for x in summaries),
        "predictions",
    )
    print("Matched", browser["reference"])
    print("Uniform", browser["extra"])


if __name__ == "__main__":
    main()
