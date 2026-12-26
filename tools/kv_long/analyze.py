#!/usr/bin/env python3
"""Statistical analysis of the 2,700-evaluation Long-Context KV-Cache Quantization Study.

Computes for the balanced 4-model x 5-KV x 3-context (8K/32K/64K) x 45-item matrix:
  - Accuracy + Wilson 95% CIs
  - Exact paired McNemar two-sided p-values (each KV vs f16_f16, plus q8_q4 vs q4_q8)
  - Paired flip counts (gained / lost vs f16_f16)
  - Task-level breakdown (mk_niah, var_track, agg_qa)
  - Actual CUDA peak VRAM (MiB & GiB saved vs f16_f16)
  - Median prefill & decode tok/s (% change vs f16_f16)
  - Truncation / reasoning audit (verifying zero confounding from max_tokens or thinking)
"""

from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

MODELS = [
    ("qwen3-coder-30b", "Qwen3-Coder-30B-A3B", "Pure full GQA (MoE, 48/48 full-attn layers)"),
    ("gemma4-26b",      "Gemma-4-26B-A4B",     "Sliding-window + global (MoE, 30 layers)"),
    ("qwen38-27b",      "Qwen3.8-27B",         "DeltaNet linear + full attn (Dense, 64 layers)"),
    ("qwen4-35b",       "Qwen4-35B-A3B",       "Hybrid MoE + Engram (40 layers)"),
]
KVS = ["f16_f16", "q8_q8", "q8_q4", "q4_q8", "q4_q4"]
KV_DISPLAY = {
    "f16_f16": "F16 / F16",
    "q8_q8":   "Q8 / Q8",
    "q8_q4":   "Q8 K / Q4 V",
    "q4_q8":   "Q4 K / Q8 V",
    "q4_q4":   "Q4 / Q4",
}
CTXS = [8192, 32768, 65536]
TASKS = ["mk_niah", "var_track", "agg_qa"]


def mcnemar_exact_p(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar p-value for discordant pairs (b=gained, c=lost)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # P(X <= k) for X ~ Binomial(n, 0.5)
    prob = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * prob)


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def load_rows(data_dir: Path) -> tuple[list[dict], list[dict]]:
    rows = []
    metas = []
    for p in sorted(data_dir.glob("full-*.jsonl")):
        if p.name.endswith(".meta.jsonl"):
            for ln in p.read_text().splitlines():
                if ln.strip():
                    metas.append(json.loads(ln))
        else:
            for ln in p.read_text().splitlines():
                if ln.strip():
                    rows.append(json.loads(ln))
    # Deduplicate safely if needed
    seen = {}
    for r in rows:
        key = (r["model"], r["kv_label"], r["ctx_size"], r["task"], r["item_idx"])
        seen[key] = r
    return list(seen.values()), metas


def main() -> None:
    data_dir = Path("kv-long-study/data")
    all_rows, all_metas = load_rows(data_dir)
    main_rows = [r for r in all_rows if r["ctx_size"] in CTXS]
    bonus_128k = [r for r in all_rows if r["ctx_size"] == 131072]

    print(f"Main balanced dataset (8K/32K/64K): {len(main_rows)} rows (expected 2700)")
    print(f"Bonus 128K rows (pre-credit-cap):   {len(bonus_128k)} rows")

    # Data quality audit
    len_trunc = sum(1 for r in main_rows if r.get("finish_reason") == "length")
    had_reas = sum(1 for r in main_rows if r.get("had_reasoning"))
    cache_hits = sum(1 for r in main_rows if (r.get("cache_n") or 0) > 0)
    print(f"Audit: finish_reason=length: {len_trunc}/{len(main_rows)} | had_reasoning: {had_reas} | prompt_cache_hits: {cache_hits}")

    # Index by (model, ctx, kv) and by exact item key for paired tests
    by_cell: dict[tuple, list[dict]] = defaultdict(list)
    by_item: dict[tuple, dict] = {}
    for r in main_rows:
        by_cell[(r["model"], r["ctx_size"], r["kv_label"])].append(r)
        by_item[(r["model"], r["ctx_size"], r["kv_label"], r["task"], r["item_idx"])] = r

    # Verify 100% completeness of 2700 balanced matrix
    for slug, _, _ in MODELS:
        for ctx in CTXS:
            for kv in KVS:
                n = len(by_cell[(slug, ctx, kv)])
                assert n == 45, f"Missing rows for {(slug, ctx, kv)}: {n}"
    print("BALANCE CHECK PASSED: all 60 cells have exactly 45/45 paired evaluations.\n")

    summary_out = {
        "study": "Long-Context KV-Cache Quantization Study",
        "hardware": "NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM), llama.cpp b13721 (CUDA 12.8, Flash Attention on)",
        "total_balanced_evals": len(main_rows),
        "bonus_128k_evals": len(bonus_128k),
        "audit": {
            "truncations_length": len_trunc,
            "had_reasoning": had_reas,
            "prompt_cache_hits": cache_hits,
        },
        "models": [],
        "cells": [],
        "paired_tests": [],
        "task_breakdown_64k": [],
        "bonus_128k_summary": [],
    }

    for slug, name, arch in MODELS:
        summary_out["models"].append({"slug": slug, "name": name, "arch": arch})
        print(f"================ {name} ({arch}) ================")
        for ctx in CTXS:
            f16_rows = by_cell[(slug, ctx, "f16_f16")]
            f16_vram = max(r["vram_mib"] for r in f16_rows)
            f16_dc = statistics.median([r["decode_tok_s"] for r in f16_rows if r.get("decode_tok_s")])
            f16_pp = statistics.median([r["prompt_tok_s"] for r in f16_rows if r.get("prompt_tok_s")])
            print(f"\n  --- Context {ctx // 1024}K ---")
            for kv in KVS:
                rs = by_cell[(slug, ctx, kv)]
                ok = sum(int(r["correct"]) for r in rs)
                n = len(rs)
                acc = ok / n
                lo, hi = wilson_ci(ok, n)
                vram = max(r["vram_mib"] for r in rs)
                vram_saved_gib = round((f16_vram - vram) / 1024.0, 2)
                dc_med = statistics.median([r["decode_tok_s"] for r in rs if r.get("decode_tok_s")])
                pp_med = statistics.median([r["prompt_tok_s"] for r in rs if r.get("prompt_tok_s")])
                dc_pct = round(100.0 * (dc_med - f16_dc) / f16_dc, 1)
                pp_pct = round(100.0 * (pp_med - f16_pp) / f16_pp, 1)

                # Paired comparison vs f16_f16
                gained = lost = 0
                for task in TASKS:
                    for idx in range(15):
                        a = by_item[(slug, ctx, "f16_f16", task, idx)]["correct"]
                        b = by_item[(slug, ctx, kv, task, idx)]["correct"]
                        if b and not a:
                            gained += 1
                        elif a and not b:
                            lost += 1
                p_val = mcnemar_exact_p(gained, lost)
                delta_pp = round((ok - sum(int(r["correct"]) for r in f16_rows)) / n * 100.0, 1)

                cell_rec = {
                    "model": slug,
                    "model_name": name,
                    "ctx_size": ctx,
                    "kv_label": kv,
                    "kv_display": KV_DISPLAY[kv],
                    "correct": ok,
                    "n": n,
                    "accuracy": round(acc * 100.0, 1),
                    "ci_lo": round(lo * 100.0, 1),
                    "ci_hi": round(hi * 100.0, 1),
                    "delta_pp_vs_f16": delta_pp,
                    "gained_vs_f16": gained,
                    "lost_vs_f16": lost,
                    "mcnemar_p_vs_f16": round(p_val, 5),
                    "peak_vram_mib": vram,
                    "vram_saved_gib": vram_saved_gib,
                    "median_decode_tok_s": round(dc_med, 1),
                    "decode_pct_vs_f16": dc_pct,
                    "median_prefill_tok_s": round(pp_med, 0),
                    "prefill_pct_vs_f16": pp_pct,
                }
                summary_out["cells"].append(cell_rec)
                sig = "**" if p_val < 0.01 else ("*" if p_val < 0.05 else "")
                print(
                    f"    {KV_DISPLAY[kv]:11s} | acc={acc*100:5.1f}% ({ok:2d}/45) "
                    f"d={delta_pp:+5.1f}pp (+{gained}/-{lost}, p={p_val:.4f}{sig:2s}) | "
                    f"VRAM={vram:5d} MiB ({vram_saved_gib:+5.2f} GiB) | "
                    f"dec={dc_med:5.1f} t/s ({dc_pct:+5.1f}%) | pp={pp_med:5.0f}"
                )

            # Direct paired test: q8_q4 (8-bit K / 4-bit V) vs q4_q8 (4-bit K / 8-bit V)
            q8k_wins = q4k_wins = 0
            for task in TASKS:
                for idx in range(15):
                    a = by_item[(slug, ctx, "q8_q4", task, idx)]["correct"]
                    b = by_item[(slug, ctx, "q4_q8", task, idx)]["correct"]
                    if a and not b:
                        q8k_wins += 1
                    elif b and not a:
                        q4k_wins += 1
            p_asym = mcnemar_exact_p(q8k_wins, q4k_wins)
            summary_out["paired_tests"].append({
                "model": slug,
                "ctx_size": ctx,
                "comparison": "q8_q4_vs_q4_q8",
                "q8k_only": q8k_wins,
                "q4k_only": q4k_wins,
                "mcnemar_p": round(p_asym, 5),
            })
            if q8k_wins + q4k_wins > 0:
                print(f"    [Asymmetry q8_q4 vs q4_q8]: Q8K-only={q8k_wins}, Q4K-only={q4k_wins}, McNemar p={p_asym:.4f}")

        # 64K task breakdown
        print(f"\n  --- 64K Task Breakdown ({name}) ---")
        for task in TASKS:
            row_str = f"    {task:10s} | "
            t_rec = {"model": slug, "task": task, "scores": {}}
            for kv in KVS:
                rs = [r for r in by_cell[(slug, 65536, kv)] if r["task"] == task]
                ok = sum(int(r["correct"]) for r in rs)
                t_rec["scores"][kv] = {"ok": ok, "n": len(rs), "pct": round(100 * ok / len(rs), 1)}
                row_str += f"{KV_DISPLAY[kv]}={ok:2d}/15 ({100*ok/len(rs):4.0f}%)  "
            summary_out["task_breakdown_64k"].append(t_rec)
            print(row_str)
        print()

    # Pooled across all 4 models at 64K (n=180 paired items per KV config!)
    print("================ POOLED ACROSS ALL 4 MODELS AT 64K (n=180 per KV) ================")
    for kv in KVS:
        ok = sum(int(by_item[(slug, 65536, kv, t, i)]["correct"]) for slug, _, _ in MODELS for t in TASKS for i in range(15))
        gained = lost = 0
        for slug, _, _ in MODELS:
            for t in TASKS:
                for i in range(15):
                    a = by_item[(slug, 65536, "f16_f16", t, i)]["correct"]
                    b = by_item[(slug, 65536, kv, t, i)]["correct"]
                    if b and not a:
                        gained += 1
                    elif a and not b:
                        lost += 1
        p_val = mcnemar_exact_p(gained, lost)
        print(f"  {KV_DISPLAY[kv]:11s} | {ok:3d}/180 ({100*ok/180:5.1f}%) | +{gained}/-{lost} vs F16 (McNemar p={p_val:.5f})")

    # Pooled asymmetry at 64K: q8_q4 vs q4_q8 across all 4 models (n=180)
    q8k_w = q4k_w = 0
    for slug, _, _ in MODELS:
        for t in TASKS:
            for i in range(15):
                a = by_item[(slug, 65536, "q8_q4", t, i)]["correct"]
                b = by_item[(slug, 65536, "q4_q8", t, i)]["correct"]
                if a and not b:
                    q8k_w += 1
                elif b and not a:
                    q4k_w += 1
    print(f"  Pooled 64K asymmetry (Q8K/Q4V vs Q4K/Q8V): Q8K-only={q8k_w}, Q4K-only={q4k_w}, McNemar p={mcnemar_exact_p(q8k_w, q4k_w):.5f}")

    # Bonus 128K cells that finished completely (n=45)
    by_128 = defaultdict(list)
    for r in bonus_128k:
        by_128[(r["model"], r["kv_label"])].append(r)
    print("\n================ BONUS 128K COMPLETE CELLS (n=45) ================")
    for (slug, kv), rs in sorted(by_128.items()):
        if len(rs) == 45:
            ok = sum(int(r["correct"]) for r in rs)
            vram = max(r["vram_mib"] for r in rs)
            dc = statistics.median([r["decode_tok_s"] for r in rs if r.get("decode_tok_s")])
            rec = {"model": slug, "kv_label": kv, "ok": ok, "n": 45, "acc": round(100 * ok / 45, 1), "vram_mib": vram, "decode_tok_s": round(dc, 1)}
            summary_out["bonus_128k_summary"].append(rec)
            print(f"  {slug:16s} {KV_DISPLAY[kv]:11s} | {ok:2d}/45 ({100*ok/45:5.1f}%) | VRAM={vram} MiB | dec={dc:.1f} t/s")

    out_path = Path("kv-long-study/data/analysis_summary.json")
    out_path.write_text(json.dumps(summary_out, indent=2) + "\n")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
