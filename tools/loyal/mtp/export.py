"""Audit the paired llama-server buffer plans and export the browser table."""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def table(file):
    with file.open(newline="") as stream:
        for record in csv.DictReader(stream):
            yield {
                k: v if k in {"variant", "kv_type"} else int(v)
                for k, v in record.items()
            }


def audit(plans, cli, proof):
    old = {(r["kv_type"], r["context_tokens"]): r for r in cli}
    expected = {(k, 2**p) for k in ("f16", "q8_0", "q4_0") for p in range(11, 19)}
    require(set(old) == expected, "Incomplete reference")
    # Cross-check no-alloc model sizes against the actual tensor payload sums.
    target = proof["target_tensor_bytes"]
    head = proof["prediction_tensor_bytes"]
    separate = 1_680_271_936 - 10_945_088  # ggml-org file minus the GGUF header
    require(target == 6_152_718_336 and head == 238_983_168, "Unexpected payload")
    rows = {}
    for r in plans:
        kv, ctx, variant, n = (
            r[k] for k in ("kv_type", "context_tokens", "variant", "draft_max")
        )
        require((kv, ctx) in expected, "Unknown context or cache")
        mode = ("fused", "separate") if n else ("plain", "fused_off")
        require(n in range(4) and variant in mode, "Unknown draft")
        key = (kv, ctx, variant, n)
        require(key not in rows, "Duplicate plan")
        rows[key] = r
        require(
            r["model_bytes"] == target + head * (variant == "fused"), "Target weights"
        )
        require(
            r["draft_model_bytes"] == separate * (variant == "separate"),
            "Draft weights",
        )
        # A Qwen3.8 full-attention MTP block has 4 KV heads of width 256.
        require(
            r["draft_context_bytes"] == (2 * 4 * 256 * 2 * ctx if n else 0), "Draft KV"
        )
        extra = (n + 1) * 3_557_376 if n else 0
        require(
            r["context_bytes"] == old[kv, ctx]["context_bytes"] + extra,
            "Rollback space",
        )
        a, b = r["compute_bytes"], r["draft_compute_bytes"]
        require(a > 0 and ((b > 0) if n else (b == 0)), "Compute buffers")
        require(r["shared_compute_bytes"] == min(a, b), "Compute overlap")
        total = (
            r["model_bytes"]
            + r["draft_model_bytes"]
            + r["context_bytes"]
            + r["draft_context_bytes"]
            + max(a, b)
        )
        require(r["total_bytes"] == total, "Inconsistent total")

    require(len(rows) == 192, "Incomplete combinations")
    result = {}
    for kv, ctx in sorted(expected):
        plain = rows[kv, ctx, "plain", 0]["total_bytes"]
        require(
            plain == rows[kv, ctx, "fused_off", 0]["total_bytes"],
            "Unused MTP weights were counted",
        )
        sizes = [plain]
        for n in (1, 2, 3):
            merged = rows[kv, ctx, "fused", n]["total_bytes"]
            split = rows[kv, ctx, "separate", n]["total_bytes"]
            require(
                merged - plain > head and split - merged == separate - head,
                "Mismatched pair",
            )
            sizes.append([merged, split])
        result.setdefault(kv, {})[ctx] = sizes
    return result


if __name__ == "__main__":
    print(
        json.dumps(
            audit(
                table(DATA / "loyal-mtp-memory.csv"),
                table(DATA / "loyal-6gb-memory.csv"),
                json.loads((DATA / "loyal-mtp-verification.json").read_bytes()),
            ),
            indent=2,
        )
    )
