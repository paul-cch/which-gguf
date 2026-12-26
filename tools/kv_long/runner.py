#!/usr/bin/env python3
"""GPU benchmark runner executed directly on the RunPod H100/A100 instance.

Runs llama-server (b13721 CUDA) across:
  models x kv_configs x context_lengths x tasks x items

Logs every single prompt evaluation to an append-only JSONL file so progress is
never lost and can resume cleanly. Also captures actual CUDA VRAM (nvidia-smi)
and exact llama.cpp KV-buffer MiB from server startup logs.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from tasks import generate_item, grade_reply

KV_CONFIGS = [
    ("f16_f16", "f16", "f16"),
    ("q8_q8", "q8_0", "q8_0"),
    ("q8_q4", "q8_0", "q4_0"),
    ("q4_q8", "q4_0", "q8_0"),
    ("q4_q4", "q4_0", "q4_0"),
]

# Context window -> target prompt token count (leaving headroom for chat template + 64-tok reply)
CTX_SPECS = [
    (8192, 7200),
    (32768, 30500),
    (65536, 62000),
    (131072, 122000),
]

TASKS = ["mk_niah", "var_track", "agg_qa"]


def http_json(port: int, path: str, body: dict | None = None, timeout: int = 300) -> dict:
    url = f"http://127.0.0.1:{port}{path}"
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_gpu_vram_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return -1


def parse_kv_mib_from_log(log_path: Path) -> dict:
    """Extract llama.cpp KV buffer size and actual type_k/type_v from server startup log."""
    txt = log_path.read_text(errors="replace")
    # Match both classic "KV buffer size = X MiB" and newer "CUDA0 KV buffer size = X MiB" / "size = X MiB (... K (...) / V (...))"
    kv_matches = re.findall(r"KV buffer size\s*=\s*([0-9.]+)\s*MiB", txt)
    if not kv_matches:
        kv_matches = re.findall(r"llama_kv_cache(?:_unified)?:\s*size\s*=\s*([0-9.]+)\s*MiB", txt)
    rs_matches = re.findall(r"RS buffer size\s*=\s*([0-9.]+)\s*MiB", txt)
    if not rs_matches:
        rs_matches = re.findall(r"llama_memory_recurrent:\s*size\s*=\s*([0-9.]+)\s*MiB", txt)
    kv_total = round(sum(float(x) for x in kv_matches), 2) if kv_matches else None
    rs_total = round(sum(float(x) for x in rs_matches), 2) if rs_matches else None
    type_k = re.findall(r"type_k\s*=\s*(\S+)", txt)
    type_v = re.findall(r"type_v\s*=\s*(\S+)", txt)
    if not type_k:
        m = re.search(r"K\s*\(([^)]+)\).*?V\s*\(([^)]+)\)", txt)
        if m:
            type_k, type_v = [m.group(1)], [m.group(2)]
    mem_lines = [ln.strip() for ln in txt.splitlines() if any(k in ln.lower() for k in ("kv", "mib", "buffer", "type_k", "cache"))][:10]
    return {
        "kv_buffer_mib": kv_total,
        "rs_buffer_mib": rs_total,
        "type_k_logged": type_k[-1] if type_k else None,
        "type_v_logged": type_v[-1] if type_v else None,
        "mem_lines": mem_lines,
    }


def download_model(model: dict, model_dir: Path) -> Path:
    """Download pinned GGUF file(s) from Hugging Face directly via aria2c/curl."""
    dest_dir = model_dir / model["slug"]
    dest_dir.mkdir(parents=True, exist_ok=True)
    first_file = None
    for f in model["files"]:
        fname = Path(f["path"]).name
        out_path = dest_dir / fname
        if first_file is None:
            first_file = out_path
        if out_path.exists() and out_path.stat().st_size == f["bytes"]:
            print(f"[dl] cached {fname} ({f['bytes'] / 1e9:.2f} GB)", flush=True)
            continue
        url = f"https://huggingface.co/{model['repo']}/resolve/{model['revision']}/{f['path']}"
        print(f"[dl] fetching {fname} ({f['bytes'] / 1e9:.2f} GB)...", flush=True)
        t0 = time.time()
        # Use aria2c if available for blazing multi-stream HF download, else curl
        if subprocess.run(["which", "aria2c"], capture_output=True).returncode == 0:
            subprocess.check_call([
                "aria2c", "-x", "16", "-s", "16", "-k", "4M",
                "--allow-overwrite=true", "--console-log-level=error", "--summary-interval=0",
                "-d", str(dest_dir), "-o", fname, url,
            ])
        else:
            subprocess.check_call(["curl", "-fsSL", "--retry", "3", "-o", str(out_path), url])
        actual_sz = out_path.stat().st_size
        assert actual_sz == f["bytes"], f"Size mismatch for {fname}: got {actual_sz}, expected {f['bytes']}"
        print(f"[dl] done {fname} in {time.time() - t0:.1f}s ({actual_sz / 1e6 / max(0.1, time.time() - t0):.0f} MB/s)", flush=True)
    assert first_file is not None
    return first_file


def start_server(
    llama_server: str,
    model_path: Path,
    port: int,
    ctx_size: int,
    ctk: str,
    ctv: str,
    log_path: Path,
    extra_args: list[str],
) -> subprocess.Popen:
    cmd = [
        llama_server,
        "-m", str(model_path),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-c", str(ctx_size),
        "-ngl", "999",
        "-fa", "on",
        "-ctk", ctk,
        "-ctv", ctv,
        "-np", "1",
        "-b", "2048",
        "-ub", "512",
        "--cache-ram", "0",
        "--no-context-shift",
        "--no-webui",
        "--no-warmup",
        *extra_args,
    ]
    log_f = log_path.open("w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < 240:
        if proc.poll() is not None:
            log_f.close()
            tail = log_path.read_text(errors="replace")[-2000:]
            raise RuntimeError(f"llama-server exited early (code {proc.returncode}):\n{tail}")
        try:
            health = http_json(port, "/health", timeout=2)
            if health.get("status") == "ok":
                return proc
        except Exception:
            time.sleep(0.5)
    proc.terminate()
    raise RuntimeError(f"llama-server did not become healthy within 240s")


def stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def detect_reasoning_flag(llama_server: str) -> list[str]:
    out = subprocess.run([llama_server, "--help"], capture_output=True, text=True).stdout
    if "--reasoning " in out or "--reasoning\n" in out:
        return ["--reasoning", "off"]
    if "--reasoning-budget" in out:
        return ["--reasoning-budget", "0"]
    return []


def run_study(args: argparse.Namespace) -> None:
    models = json.loads(Path(args.models_json).read_text())
    wanted_slugs = set(args.models.split(",")) if args.models else {m["slug"] for m in models}
    models = [m for m in models if m["slug"] in wanted_slugs]
    assert models, f"No models matched {args.models}"

    kv_wanted = set(args.kv.split(",")) if args.kv else {k[0] for k in KV_CONFIGS}
    kv_list = [k for k in KV_CONFIGS if k[0] in kv_wanted]

    ctx_wanted = {int(x) for x in args.ctx.split(",")} if args.ctx else {c[0] for c in CTX_SPECS}
    ctx_list = [c for c in CTX_SPECS if c[0] in ctx_wanted]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / f"results_{args.run_tag}.jsonl"
    server_meta_path = out_dir / f"server_meta_{args.run_tag}.jsonl"

    # Load already-completed keys for safe resume
    done_keys: set[tuple] = set()
    if results_path.exists():
        for line in results_path.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            done_keys.add((r["model"], r["kv_label"], r["ctx_size"], r["task"], r["item_idx"]))
        print(f"[resume] {len(done_keys)} completed trials already in {results_path}", flush=True)

    extra_args = detect_reasoning_flag(args.llama_server)
    print(f"[init] reasoning args: {extra_args}", flush=True)

    model_dir = Path(args.model_dir)
    port = args.port

    for model in models:
        slug = model["slug"]
        print(f"\n================ MODEL: {slug} ({model['name']}) ================", flush=True)
        model_path = download_model(model, model_dir)

        # Calibrate prompt cache once per model using f16 at max ctx so every KV config gets BYTE-IDENTICAL prompts!
        prompt_cache: dict[tuple[int, str, int], object] = {}

        for ctx_size, target_toks in ctx_list:
            for kv_label, ctk, ctv in kv_list:
                # Check if all trials for this (slug, kv_label, ctx_size) are already done
                pending = [
                    (task, idx)
                    for task in TASKS
                    for idx in range(args.n_items)
                    if (slug, kv_label, ctx_size, task, idx) not in done_keys
                ]
                if not pending:
                    print(f"[skip] {slug} ctx={ctx_size} kv={kv_label} already complete", flush=True)
                    continue

                log_path = out_dir / f"server_{slug}_{ctx_size}_{kv_label}.log"
                print(f"[server] starting {slug} ctx={ctx_size} ctk={ctk} ctv={ctv} ({len(pending)} pending)...", flush=True)
                t_srv = time.time()
                proc = start_server(args.llama_server, model_path, port, ctx_size, ctk, ctv, log_path, extra_args)
                try:
                    kv_info = parse_kv_mib_from_log(log_path)
                    idle_vram = get_gpu_vram_mib()
                    print(
                        f"[server] ready in {time.time() - t_srv:.1f}s | kv_mib={kv_info['kv_buffer_mib']} "
                        f"rs_mib={kv_info['rs_buffer_mib']} vram_mib={idle_vram} "
                        f"logged=({kv_info['type_k_logged']}/{kv_info['type_v_logged']})",
                        flush=True,
                    )

                    # Tokenize helper for calibrating prompts once per (model, ctx_size)
                    def tok_len(text: str) -> int:
                        res = http_json(port, "/tokenize", {"content": text, "add_special": True}, timeout=60)
                        return len(res["tokens"])

                    peak_vram = idle_vram
                    n_ok = 0
                    n_run = 0
                    t_batch = time.time()

                    for task, idx in pending:
                        pkey = (ctx_size, task, idx)
                        if pkey not in prompt_cache:
                            prompt_cache[pkey] = generate_item(
                                task=task,
                                item_idx=idx,
                                target_tokens=target_toks,
                                tokenize_fn=tok_len,
                                max_tokens_allowed=ctx_size - 256,
                            )
                        item = prompt_cache[pkey]

                        req_body = {
                            "model": slug,
                            "messages": [{"role": "user", "content": item.prompt}],
                            "temperature": 0.0,
                            "top_k": 1,
                            "seed": 42,
                            "max_tokens": 512,
                            "cache_prompt": False,
                            "stream": False,
                            "reasoning_effort": "none",
                        }
                        t0 = time.time()
                        resp = http_json(port, "/v1/chat/completions", req_body, timeout=600)
                        wall_ms = round((time.time() - t0) * 1000.0, 2)

                        cur_vram = get_gpu_vram_mib()
                        if cur_vram > peak_vram:
                            peak_vram = cur_vram

                        choice = resp["choices"][0]
                        msg = choice["message"]
                        content = msg.get("content") or ""
                        reasoning_content = msg.get("reasoning_content") or ""
                        timings = resp.get("timings", {})
                        usage = resp.get("usage", {})

                        grade = grade_reply(task, item.expected, content, item.meta)
                        n_run += 1
                        n_ok += int(grade["correct"])

                        row = {
                            "model": slug,
                            "model_name": model["name"],
                            "architecture": model["architecture"],
                            "kv_label": kv_label,
                            "ctk": ctk,
                            "ctv": ctv,
                            "ctx_size": ctx_size,
                            "target_tokens": target_toks,
                            "task": task,
                            "item_idx": idx,
                            "depths": item.depths,
                            "expected": item.expected,
                            "reply": content[:500],
                            "had_reasoning": bool(reasoning_content),
                            "reasoning_len": len(reasoning_content),
                            "finish_reason": choice.get("finish_reason"),
                            "parsed": grade["parsed"],
                            "correct": grade["correct"],
                            "partial": grade["partial"],
                            "prompt_tokens": timings.get("prompt_n") or usage.get("prompt_tokens"),
                            "completion_tokens": timings.get("predicted_n") or usage.get("completion_tokens"),
                            "cache_n": timings.get("cache_n", 0),
                            "prompt_ms": timings.get("prompt_ms"),
                            "decode_ms": timings.get("predicted_ms"),
                            "prompt_tok_s": timings.get("prompt_per_second"),
                            "decode_tok_s": timings.get("predicted_per_second"),
                            "wall_ms": wall_ms,
                            "vram_mib": cur_vram,
                            "kv_buffer_mib": kv_info["kv_buffer_mib"],
                            "rs_buffer_mib": kv_info["rs_buffer_mib"],
                        }
                        with results_path.open("a") as f:
                            f.write(json.dumps(row) + "\n")
                        print("KV_ROW " + json.dumps(row, separators=(",", ":")), flush=True)
                        done_keys.add((slug, kv_label, ctx_size, task, idx))

                        if n_run % 5 == 0 or n_run == len(pending):
                            dt = time.time() - t_batch
                            rate = dt / n_run
                            eta = rate * (len(pending) - n_run)
                            print(
                                f"  [{slug} ctx={ctx_size} {kv_label}] {n_run}/{len(pending)} "
                                f"acc={n_ok}/{n_run} ({100*n_ok/n_run:.1f}%) "
                                f"last={row['prompt_tokens']}tok/{wall_ms/1000:.1f}s "
                                f"({row['prompt_tok_s']:.0f} pp/s) eta={eta/60:.1f}m",
                                flush=True,
                            )

                    meta_rec = {
                        "model": slug,
                        "ctx_size": ctx_size,
                        "kv_label": kv_label,
                        "ctk": ctk,
                        "ctv": ctv,
                        "idle_vram_mib": idle_vram,
                        "peak_vram_mib": peak_vram,
                        **kv_info,
                        "n_run": n_run,
                        "n_ok": n_ok,
                        "elapsed_s": round(time.time() - t_batch, 2),
                    }
                    with server_meta_path.open("a") as f:
                        f.write(json.dumps(meta_rec) + "\n")
                    print("KV_META " + json.dumps(meta_rec, separators=(",", ":")), flush=True)
                finally:
                    stop_server(proc)

        if args.cleanup_model:
            for f in (model_dir / slug).glob("*.gguf"):
                f.unlink()
            print(f"[cleanup] deleted GGUF weights for {slug}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llama-server", required=True)
    ap.add_argument("--models-json", default="models.json")
    ap.add_argument("--models", default="", help="Comma-separated model slugs")
    ap.add_argument("--kv", default="", help="Comma-separated kv labels")
    ap.add_argument("--ctx", default="", help="Comma-separated ctx sizes")
    ap.add_argument("--n-items", type=int, default=15)
    ap.add_argument("--model-dir", default="/workspace/models")
    ap.add_argument("--out-dir", default="/workspace/results")
    ap.add_argument("--run-tag", default="main")
    ap.add_argument("--port", type=int, default=8088)
    ap.add_argument("--cleanup-model", action="store_true")
    args = ap.parse_args()
    run_study(args)


if __name__ == "__main__":
    main()
