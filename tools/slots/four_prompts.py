"""Send four token arrays in one llama.cpp completion and verify cache preemption."""

import argparse
import http.client
import json
import os
import re
import shutil
import signal
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import probe_slots as ps

check = ps.require
MODEL = "ed5fa30c487b282ec156c29062f1222e5c20875a944ac98289dbd242e947f747"
WORDS = (" rain", " sun", " rock", " sea")
TOKEN_IDS = [5249, 2388, 4022, 3426]
MODES = {
    "auto": (1024, None, None, None),
    "separate": (1024, 4, None, None),
    "shared": (1024, 4, True, None),
    "capped": (1024, 4, True, 256),
}
INPUTS = {
    "balanced": [239] * 4,
    "full-during-reply": [248] * 4,
    "full-during-input": [320] * 4,
    "uneven": [512, 128, 64, 32],
}
REPLY = 16


def counters(sock):
    c = ps.Unix(str(sock), timeout=30)
    try:
        c.request("GET", "/metrics", headers={"Host": "localhost"})
        resp = c.getresponse()
        text = resp.read(65537).decode()
        check(resp.status == 200 and len(text) <= 65536)
    finally:
        c.close()
    counts = {}
    for key in ["kv_preemptions_total", "kv_preempted_tokens_total"]:
        (value,) = re.findall(r"^llamacpp:" + key + r" (\d+)$", text, re.MULTILINE)
        counts[key] = int(value)
    return counts


def batch(server, model, mode, workload):
    options = ps.flags(MODES[mode]) + ["--metrics"]
    lengths = INPUTS[workload]
    with ps.serve(server, model, options) as (sock, lines):
        slot = ps.request(sock, "/props")["default_generation_settings"]["n_ctx"]
        ids = []
        for word in WORDS:
            status, data = ps.get(
                sock, "/tokenize", {"content": word, "add_special": False}
            )
            check(status == 200)
            ids.append(data["tokens"][0])
        check(ids == TOKEN_IDS)
        check(not any(counters(sock).values()))
        status, result = ps.get(
            sock,
            "/completion",
            {
                "prompt": [[k] * n for k, n in zip(ids, lengths, strict=True)],
                "n_predict": REPLY,
                "temperature": 0,
                "ignore_eos": True,
                "cache_prompt": False,
            },
        )
        metrics = counters(sock)
    log = "\n".join(lines)
    seen = ps.measure(log)
    check(seen["pool"] == 1024 and seen["slots"] == 4 and slot == seen["slot"])
    check(seen["unified"] == (mode != "separate"))
    check(slot == (256 if mode in ("capped", "separate") else 1024))
    paused = [
        {"slot": int(k), "tokens": int(n), "busy": int(count)}
        for k, n, count in re.findall(
            r"id\s+(\d+) \| task \d+ \| KV cache is full, pausing the request "
            r"to recompute it later, n_tokens = (\d+), n_slots_busy = (\d+)",
            log,
        )
    ]
    resumed = [
        {"slot": int(k), "tokens": int(n)}
        for k, n in re.findall(
            r"id\s+(\d+) \| task \d+ \| recomputed (\d+) tokens, resuming the request",
            log,
        )
    ]
    check(len(paused) == len(resumed) == metrics["kv_preemptions_total"])
    check(sum(v["tokens"] for v in paused) == metrics["kv_preempted_tokens_total"])
    check(
        sorted((v["slot"], v["tokens"]) for v in paused)
        == sorted((v["slot"], v["tokens"]) for v in resumed)
    )
    row = {
        "mode": mode,
        "workload": workload,
        "args": options,
        "inputs": lengths,
        "reply": REPLY,
        "slot": slot,
        "unified": seen["unified"],
        "status": status,
        "metrics": metrics,
        "paused": paused,
        "resumed": resumed,
    }
    if status == 400:
        error = result["error"]
        check(error["type"] == "exceed_context_size_error")
        check(error["n_ctx"] == slot and error["n_prompt_tokens"] >= slot)
        check(error["n_prompt_tokens"] in lengths)
        row["error"] = error["type"]
        row["refused_input"] = error["n_prompt_tokens"]
        return row
    check(status == 200 and len(result) == len(lengths) and max(lengths) < slot)
    check(sorted(item["id_slot"] for item in result) == list(range(4)))
    fields = (
        "index",
        "id_slot",
        "tokens_predicted",
        "tokens_evaluated",
        "tokens_cached",
        "truncated",
        "stop_type",
    )
    results = sorted(result, key=lambda x: x["index"])
    check([item["index"] for item in results] == list(range(4)))
    check([item["tokens_evaluated"] for item in results] == lengths)
    row["responses"] = [{k: item[k] for k in fields} for item in results]
    return row


def run(args):
    check(
        sys.platform.startswith("linux") and sys.version_info >= (3, 11),
        "Use Linux with Python 3.11+.",
    )
    check(
        not os.path.lexists(args.save) and args.save.parent.is_dir(),
        "Choose a new report filename.",
    )
    model = args.model.resolve(strict=True)
    check(ps.checksum(model) == MODEL, "Use the tested SmolLM2 135M Q4_K_M file.")
    program = shutil.which(args.server)
    check(program, "Install llama-server b13638 on PATH or specify --server.")
    server = Path(program).resolve(strict=True)
    binary = ps.checksum(server)
    rows = []
    for case in INPUTS:
        for mode in MODES:
            print(f"Checking {case}, {mode}", file=sys.stderr, flush=True)
            rows.append(batch(server, model, mode, case))
    check(ps.checksum(server) == binary and ps.checksum(model) == MODEL)
    return {
        "build": 13638,
        "commit": ps.BUILD,
        "server_sha256": binary,
        "model_sha256": MODEL,
        "sources": {
            name: ps.checksum(HERE / name)
            for name in ("probe_slots.py", "four_prompts.py")
        },
        "token_ids": TOKEN_IDS,
        "runs": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("model", type=Path)
    parser.add_argument("--server", default="llama-server")
    parser.add_argument("--save", required=True, type=Path)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, ps.interrupt)
    try:
        report = run(args)
        with args.save.open("x", encoding="utf-8") as file:
            file.write(
                json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n"
            )
        print(len(report["runs"]), "four-prompt batches verified.")
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted. Discard any partial report.\n")
    except (OSError, http.client.HTTPException):
        parser.exit(2, "Check the paths, server build and free memory.\n")
    except (ValueError, KeyError, TypeError, IndexError, AttributeError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
