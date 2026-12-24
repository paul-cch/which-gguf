"""Cross-check full files, a live llama-server log and the offline WebAssembly replay."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from snapshot import BIN, ROOT, device, require

TINY = "ggml-org/Qwen3.5-0.8B-GGUF", "Q8_0"
LARGE = "unsloth/Qwen4-35B-A3B-GGUF", "UD-Q4_K_M"
GEMMA = "ggml-org/gemma-4-E2B-it-GGUF", "Q4_0"
ASSISTANT = "mtp-gemma-4-E2B-it-Q4_0.gguf"


def setting(r):
    return r["kv_type"], int(r["context_tokens"]), int(r["draft_max"])


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def compare(raw, rows, model, draft=""):
    full = {setting(r): r for r in raw}
    targets = [
        r
        for r in rows
        if (r["repo_id"], r["quant"]) == model and r.get("draft_file", "") == draft
    ]
    require(
        len(raw) == len(full) == len(targets) == (105 if draft else 120)
        and {setting(r) for r in targets} == set(full),
        "Missing full-file conditions",
    )
    for row in targets:
        values = full[setting(row)]
        require(
            (not draft or values["draft_index"] == "0")
            and all(row[k] == v for k, v in values.items() if k != "draft_index"),
            "Full-file mismatch",
        )
    return full


def near(value, logged):
    # The server rounds each MiB entry separately to two decimal places.
    require(
        logged and abs(value / (2**20) - sum(logged)) <= len(logged) * 0.00501,
        "Unexpected buffer size",
    )


def gemma_buffers(plan, logs, target_count, kv, shared):
    # The assistant reads both the sliding-window and full-attention caches
    # from the target. For compressed KV it has separate rotation buffers.
    rotations = logs.get("rotation_mib", [])
    require(
        int(plan["shared_kv"]) == int(shared)
        and len(logs["KV_mib"]) == 2
        and not logs.get("RS_mib")
        and len(rotations) == (0 if kv == "f16" else 2 + 2 * int(shared)),
        "Unexpected Gemma cache layout",
    )
    near(int(plan["target_context_bytes"]), logs["KV_mib"] + rotations[:2])
    if len(rotations) > 2:
        near(int(plan["draft_context_bytes"]), rotations[2:])
    else:
        require(int(plan["draft_context_bytes"]) == 0, "Unexpected draft context")
    # The target and assistant report a separate model buffer per layer.
    # Split the log at the number of entries in the baseline run.
    if shared:
        near(int(plan["draft_model_bytes"]), logs["model_mib"][target_count:])
    else:
        require(int(plan["draft_model_bytes"]) == 0, "Unexpected draft weights")
    near(int(plan["model_bytes"]), logs["model_mib"][:target_count])


def smoke(verified, observed, *, gemma=False):
    checks = observed["results"]
    require(
        len(checks) == 3
        and {setting(r) for r in checks}
        == {("f16", 2048, 0), ("f16", 2048, 2), ("q8_0", 8192, 4)},
        "Unexpected smoke settings",
    )
    (baseline,) = [r for r in checks if not r["draft_max"]]
    target_count = len(baseline["allocations"]["model_mib"])
    for row in checks:
        settings = setting(row)
        kv, n, limit = settings
        plan = verified[settings]
        logs = row["allocations"]
        contexts = 2 if limit else 1
        require(
            logs["n_ctx"] == [n] * contexts
            and logs["n_batch"] == [512] * contexts
            and logs["n_ubatch"] == [128] * contexts
            and logs["n_seq_max"] == [1] * contexts,
            "Server parameters differ",
        )
        rollback = 0 if gemma else limit
        require(
            logs["n_outputs_max"] == ([limit + 1, 1] if limit else [1])
            and logs["n_rs_seq"] == ([rollback, 0] if limit else [0])
            and int(plan["rollback_rows"]) == rollback,
            "Output or rollback settings",
        )
        require(logs["compute_mib"], "Missing compute logs")
        if gemma:
            gemma_buffers(plan, logs, target_count, kv, bool(limit))
        else:
            require(len(logs["KV_mib"]) == contexts, "Missing server logs")
            near(int(plan["model_bytes"]), logs["model_mib"])
            near(
                int(plan["target_context_bytes"]),
                [logs["KV_mib"][0], *logs["RS_mib"], *logs.get("rotation_mib", [])],
            )
            if limit:
                near(int(plan["draft_context_bytes"]), logs["KV_mib"][1:])
        require(
            int(plan["shared_compute_bytes"])
            == min(int(plan["target_compute_bytes"]), int(plan["draft_compute_bytes"])),
            "Compute sharing differs",
        )
        compute = max(
            int(plan["target_compute_bytes"]), int(plan["draft_compute_bytes"])
        )
        for value in logs["compute_mib"]:
            near(compute, [value])
        require(
            row["cache_n"] == 0
            and row["begins_counting"]
            and row["generated"] == 32
            and bool(row["draft"]) == bool(limit)
            and 0 <= row["accepted"] <= row["draft"]
            and bool(row["accepted"]) == bool(limit),
            "Completion mismatch",
        )
    for key in ("tokens_sha256", "prompt_sha256", "prompt_n"):
        require(len({r[key] for r in checks}) == 1, "Completion or prompt changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--web", type=Path, help="Explicit browser replay report")
    args = parser.parse_args()
    dataset = ROOT / "data"
    rows = read(BIN / "plans.csv")
    tiny = compare(read(BIN / "tiny-plans.csv"), rows, TINY)
    compare(read(BIN / "qwen4-actual.csv"), rows, LARGE)
    assistant = compare(
        read(BIN / "gemma-actual.csv"), read(BIN / "separate.csv"), GEMMA, ASSISTANT
    )
    saved = json.loads((BIN / "smoke.json").read_bytes())
    index = json.loads((ROOT / "docs/catalog.json").read_bytes())
    controls = []
    for repo, quant in (TINY, LARGE, GEMMA):
        (src,) = [s for s in index["sources"] if s["repo"] == repo]
        (entry,) = [b for b in src["variants"] if b["quant"] == quant]
        if (repo, quant) == TINY:
            require(entry["files"][0]["sha256"] == saved["model_sha256"], "Smoke input")
        files = list(entry["files"])
        if (repo, quant) == GEMMA:
            (draft,) = [
                d
                for d in read(BIN / "controls.csv")
                if d["repo_id"] == repo
                and d["revision"] == src["revision"]
                and d["path"] == ASSISTANT
                and d["status"] == "planned"
            ]
            files.append(
                {
                    "path": draft["path"],
                    "bytes": int(draft["bytes"]),
                    "sha256": draft["sha256"],
                }
            )
        controls.append(
            {
                "repo": repo,
                "revision": src["revision"],
                "quant": quant,
                "files": files,
                "matches": len(assistant) if (repo, quant) == GEMMA else 120,
            }
        )
    smoke(tiny, saved)
    gemma = json.loads((BIN / "gemma-smoke.json").read_bytes())
    require(
        gemma["server_sha256"] == saved["server_sha256"]
        and gemma["prompt"] == saved["prompt"]
        and [gemma["model_sha256"], gemma["draft_sha256"]]
        == [f["sha256"] for f in controls[-1]["files"]],
        "Different Gemma inputs or runtime",
    )
    smoke(assistant, gemma, gemma=True)
    work = {
        "llama_cpp": index["llama_cpp"],
        "controls": controls,
        "cpu": saved,
        "gemma_cpu": gemma,
    }
    web = args.web or BIN / "web.json"
    if args.web is not None or web.is_file():
        replay = json.loads(web.read_bytes())
        for file in (
            "planner.wasm",
            "planner.js",
            "inspect-worker.js",
            "inspect-core.js",
        ):
            require(
                replay[file]
                == hashlib.sha256((ROOT / "docs" / file).read_bytes()).hexdigest(),
                "Browser engine changed",
            )
        require(
            replay["plans"] == 46032
            and replay["builds"] == 2185
            and replay["embedded"] == 169
            and replay["archive"] == device.SHA256
            and replay["llama_cpp"] == index["llama_cpp"]
            and replay["checker"]
            == hashlib.sha256(
                Path(__file__).with_name("check_web.py").read_bytes()
            ).hexdigest(),
            "Browser check inputs changed",
        )
        work["browser"] = replay
    (dataset / "mtp-checks.json").write_text(
        json.dumps(work, indent=2, sort_keys=True) + "\n"
    )
    print(
        "345 matched full-file plans, 6 live CPU runs, browser replay included:",
        "browser" in work,
    )


if __name__ == "__main__":
    main()
