"""Exercise a pinned Qwen GGUF or a Gemma pair in llama-server b13638."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

from runtime import complete, digest, require, serve

MODEL_SHA = "49738991d8d1441056f9048043a518bf61ff8c83bb51eed9b621358f7797da30"
GEMMA_SHA = "8e30dff3ac4c8434c49a7036fa15564bdbb6044e42bf04550bf1a096ad7e6a52"
DRAFT_SHA = "718d3a44057924d5840c65a0aeedf7929366adeeda92a2006955ccabaf645ef4"
PROMPT = "List the numbers 1 to 25 separated by commas. Return only the list."


def buffers(log):
    result = {}
    for line in log.read_text(errors="replace").splitlines():
        count = re.search(
            r":\s*(n_ctx|n_ubatch|n_batch|n_seq_max|n_rs_seq|n_outputs_max)\s+=\s+(\d+)",
            line,
        )
        size = re.search(
            r"(model|KV|RS|rotation|compute)\s+buffer size\s+=\s+([0-9.]+) MiB", line
        )
        if count:
            result.setdefault(count[1], []).append(int(count[2]))
        if size:
            result.setdefault(size[1] + "_mib", []).append(float(size[2]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--draft", type=Path, help="pinned Gemma 4 E2B Q4_0 draft")
    args = parser.parse_args()
    os.umask(0o077)
    expected = GEMMA_SHA if args.draft else MODEL_SHA
    require(digest(args.model) == expected, "Use the pinned main model")
    if args.draft:
        require(digest(args.draft) == DRAFT_SHA, "Use the pinned draft")
    results = []
    for ctx, kv, limit in [(2048, "f16", 0), (2048, "f16", 2), (8192, "q8_0", 4)]:
        with serve(
            args.server, args.model, ctx, kv, limit, args.draft if limit else None
        ) as (sock, pid, log):
            r, answer = complete(sock, pid, PROMPT, 32)
            item = {
                "context_tokens": ctx,
                "kv_type": kv,
                "draft_max": limit,
                "begins_counting": answer.replace(" ", "").startswith("1,2,3,4,5"),
                "allocations": buffers(log),
                **{k: v for k, v in r.items() if not k.endswith("_ms")},
            }
            require(
                item["draft"] > 0 if limit else item["draft"] == 0,
                "Unexpected drafting status",
            )
            results.append(item)
    print(
        json.dumps(
            {
                "model_sha256": expected,
                **({"draft_sha256": DRAFT_SHA} if args.draft else {}),
                "server_sha256": digest(args.server),
                "prompt": PROMPT,
                "results": results,
            },
            sort_keys=True,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
