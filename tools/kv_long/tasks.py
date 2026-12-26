#!/usr/bin/env python3
"""Deterministic RULER-inspired long-context benchmark generator and exact grader.

Three tasks designed to isolate distinct KV-cache quantization failure modes:
  1. mk_niah   : Multi-Key Needle-in-a-Haystack with near-collision key prefixes (3 targets among 40 records)
                 -> stresses Key-vector dot-product precision across early/mid/late depths.
  2. var_track : 4-hop variable state chaining among 6 distractor chains (with brief trace -> FINAL:)
                 -> stresses multi-hop K+V retrieval fidelity without single-token CoT floor effects.
  3. agg_qa    : List & sum 3 scattered latency entries for a target service (with brief list -> FINAL:)
                 -> stresses global attention and Value numeric readout across early/mid/late context.
"""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass
from typing import Callable

REGIONS = [
    "eu-west-1", "eu-central-1", "us-east-1", "us-west-2", "ap-northeast-1",
    "ap-southeast-2", "ca-central-1", "sa-east-1", "uk-south-1", "me-central-1",
]
COMPONENTS = [
    "ingress-proxy", "cache-tier", "wal-compactor", "event-router", "batch-worker",
    "metrics-sink", "auth-verifier", "edge-resolver", "queue-broker", "search-shard",
    "media-transcoder", "ledger-sync", "session-store", "config-watcher", "blob-reaper",
    "trace-collector", "rate-limiter", "webhook-relay", "index-builder", "schema-registry",
]
ACTIONS = [
    "drained stale TCP sockets after kernel keepalive tuning",
    "rotated TLS leaf certificates across regional load balancers",
    "rebalanced partition leaders following a rack power maintenance window",
    "trimmed idle connection pools to recover slab allocator headroom",
    "flushed checkpoint segments after write-ahead log replay completed",
    "adjusted ring-buffer batch sizes to smooth tail latency spikes",
    "shifted read replicas onto NVMe namespaces with higher queue depth",
    "throttled background compaction during peak evening traffic",
    "validated checksum manifests before promoting the canary snapshot",
    "migrated health-probe timers to avoid synchronized retry storms",
    "isolated noisy tenant workloads onto dedicated cgroup slices",
    "verified failover routing tables across both transit providers",
]
OBSERVATIONS = [
    "p99 queue wait stayed flat while throughput climbed steadily over the observation window",
    "memory fragmentation remained bounded with no unexpected page-fault regressions",
    "downstream retry counters returned to baseline within four minutes of rollout",
    "disk write amplification dropped noticeably once sequential flushing took effect",
    "packet retransmissions stayed below threshold across every cross-zone link",
    "garbage-collection pauses shortened after heap promotion ratios were narrowed",
    "cache hit rates recovered cleanly after the initial cold-start warmup period",
    "worker utilization balanced evenly across availability zones without manual pinning",
]
TEAMS = [
    "platform-core", "storage-ops", "net-reliability", "edge-delivery",
    "data-infra", "runtime-eng", "observability", "security-platform",
]
CODENAMES = [
    "alder", "birch", "cedar", "dusk", "ember", "flint", "grove", "hazel",
    "ivory", "jasper", "kestrel", "larch", "maple", "nimbus", "ochre", "pebble",
    "quartz", "rowan", "slate", "thistle", "umber", "verve", "willow", "zephyr",
]
VAR_PREFIXES = [
    "node", "slot", "wire", "port", "cell", "link", "band", "core",
    "ring", "path", "lane", "pipe", "gate", "span", "mesh", "beam",
    "flux", "grid", "rail", "zone", "bank", "deck", "helm", "quay",
]
SERVICES = [
    "checkout-svc", "invoice-engine", "catalog-api", "shipping-calc",
    "fraud-scorer", "inventory-sync", "promo-router", "refund-worker",
    "payout-ledger", "tax-resolver", "notify-hub", "cart-service",
]
ALPHANUM = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # unambiguous chars (no 0/O/1/I)


@dataclass
class BenchItem:
    task: str
    item_idx: int
    target_tokens: int
    prompt: str
    expected: str
    depths: list[float]
    meta: dict


def _filler_paragraph(rng: random.Random, para_idx: int) -> str:
    """Generate a distinct, realistic ~65-token technical ops paragraph."""
    day = 1 + (para_idx % 28)
    month = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov"][para_idx % 11]
    hour = rng.randint(0, 23)
    minute = rng.randint(0, 59)
    comp1, comp2 = rng.sample(COMPONENTS, 2)
    reg = rng.choice(REGIONS)
    team = rng.choice(TEAMS)
    act = rng.choice(ACTIONS)
    obs = rng.choice(OBSERVATIONS)
    ticket = rng.randint(1000, 9999)
    pct = rng.randint(12, 89)
    mb = rng.randint(120, 4800)
    return (
        f"Note {para_idx + 1} ({month} {day:02d} {hour:02d}:{minute:02d} UTC, {reg}, {team}, ref OPS-{ticket}): "
        f"The {comp1} team {act} while coordinating handoff with {comp2}. "
        f"Telemetry reported {obs}; steady-state utilization held near {pct}% with {mb} MiB working set."
    )


def _assemble_with_inserts(
    rng: random.Random,
    inserts: list[tuple[float, str]],
    target_filler_paras: int,
) -> tuple[str, list[float]]:
    """Place (fractional_depth, text) inserts into procedurally generated paragraphs."""
    paras = [_filler_paragraph(rng, i) for i in range(target_filler_paras)]
    indexed = sorted(enumerate(inserts), key=lambda x: x[1][0])
    out: list[str] = []
    actual_depths: dict[int, float] = {}
    ins_ptr = 0
    total_slots = target_filler_paras + len(inserts)
    for i, p in enumerate(paras):
        frac = i / max(1, target_filler_paras)
        while ins_ptr < len(indexed) and indexed[ins_ptr][1][0] <= frac:
            orig_i, (_, text) = indexed[ins_ptr]
            actual_depths[orig_i] = round(len(out) / max(1, total_slots), 4)
            out.append(text)
            ins_ptr += 1
        out.append(p)
    while ins_ptr < len(indexed):
        orig_i, (_, text) = indexed[ins_ptr]
        actual_depths[orig_i] = round(len(out) / max(1, total_slots), 4)
        out.append(text)
        ins_ptr += 1
    return "\n\n".join(out), [actual_depths[i] for i in range(len(inserts))]


def _make_mk_niah(rng: random.Random, item_idx: int, n_paras: int) -> tuple[str, str, list[float], dict]:
    """40 records organized in 10 near-collision prefix clusters of 4; 3 target keys across early/mid/late."""
    chosen_names = rng.sample(CODENAMES, 10)
    used_tokens: set[str] = set()
    records: list[tuple[str, str]] = []
    for name in chosen_names:
        base_num = rng.randint(100, 990) * 10
        offsets = rng.sample(range(1, 10), 4)
        for off in offsets:
            rid = f"srv-{name}-{base_num + off}"
            tok = "".join(rng.choice(ALPHANUM) for _ in range(6))
            while tok in used_tokens:
                tok = "".join(rng.choice(ALPHANUM) for _ in range(6))
            used_tokens.add(tok)
            records.append((rid, tok))

    # Pick 3 targets from 3 DIFFERENT near-collision clusters (so each target has 3 close decoys!)
    target_indices = [0, 4, 8]
    targets = [records[i] for i in target_indices]
    decoys = [records[i] for i in range(len(records)) if i not in target_indices]
    rng.shuffle(decoys)

    # Stratify the 3 target depths across early (6-28%), mid (38-62%), late (72-94%)
    shift = (item_idx % 7) * 0.032
    t_depths = [round(0.06 + shift, 3), round(0.39 + shift, 3), round(0.72 + shift, 3)]
    d_depths = [round(0.02 + (i + 0.5) * (0.96 / len(decoys)), 4) for i in range(len(decoys))]

    inserts = []
    for (rid, tok), dep in zip(targets + decoys, t_depths + d_depths):
        owner = rng.choice(TEAMS)
        inserts.append((dep, f"[KEY-RECORD] RECORD_ID={rid} | ACCESS_TOKEN={tok} | OWNER={owner}"))

    body, actual_depths = _assemble_with_inserts(rng, inserts, n_paras)
    t_ids = [t[0] for t in targets]
    t_toks = [t[1] for t in targets]
    prompt = (
        "Below is an operations log containing scattered [KEY-RECORD] entries. "
        "Note that several RECORD_IDs share similar prefixes and differ only in the last digit.\n\n"
        f"{body}\n\n"
        f"Question: Find the exact ACCESS_TOKEN for each of these three RECORD_IDs in order:\n"
        f"1. {t_ids[0]}\n"
        f"2. {t_ids[1]}\n"
        f"3. {t_ids[2]}\n\n"
        "Respond on one line in the exact format:\n"
        "FINAL: TOKEN1, TOKEN2, TOKEN3"
    )
    return prompt, ", ".join(t_toks), actual_depths[:3], {
        "targets": t_ids,
        "expected_tokens": t_toks,
    }


def _make_var_track(rng: random.Random, item_idx: int, n_paras: int) -> tuple[str, str, list[float], dict]:
    """4-hop state chain + 6 distractor chains; allows brief hop-by-hop trace before FINAL:."""
    n_chains = 7
    hops = 4
    used_vars: set[str] = set()
    used_vals: set[int] = set()
    chains = []
    for _ in range(n_chains):
        val = rng.randint(10000, 99999)
        while val in used_vals:
            val = rng.randint(10000, 99999)
        used_vals.add(val)
        vnames = []
        while len(vnames) < hops:
            v = f"{rng.choice(VAR_PREFIXES)}_{rng.randint(10, 99)}"
            if v not in used_vars:
                used_vars.add(v)
                vnames.append(v)
        chains.append((vnames, val))

    inserts: list[tuple[float, str]] = []
    base_shift = (item_idx % 5) * 0.03
    target_depths = [
        round(0.05 + base_shift, 3),
        round(0.30 + base_shift, 3),
        round(0.56 + base_shift, 3),
        round(0.81 + base_shift, 3),
    ]
    t_vars, t_val = chains[0]
    inserts.append((target_depths[0], f"[STATE-ASSIGN] {t_vars[0]} = {t_val}"))
    for h in range(1, hops):
        inserts.append((target_depths[h], f"[STATE-ASSIGN] {t_vars[h]} = {t_vars[h - 1]}"))

    for c_idx, (d_vars, d_val) in enumerate(chains[1:], start=1):
        jitter = (c_idx * 0.017) % 0.12
        d_deps = [0.03 + jitter, 0.27 + jitter, 0.52 + jitter, 0.77 + jitter]
        inserts.append((d_deps[0], f"[STATE-ASSIGN] {d_vars[0]} = {d_val}"))
        for h in range(1, hops):
            inserts.append((d_deps[h], f"[STATE-ASSIGN] {d_vars[h]} = {d_vars[h - 1]}"))

    body, actual_depths = _assemble_with_inserts(rng, inserts, n_paras)
    prompt = (
        "Below is an operations log containing scattered [STATE-ASSIGN] statements executed in order from top to bottom.\n\n"
        f"{body}\n\n"
        f"Question: Trace the [STATE-ASSIGN] chain backward from {t_vars[-1]} to find its 5-digit integer value.\n"
        "Briefly write each link (one short line per hop), then end with a final line in the exact format:\n"
        "FINAL: <5-digit integer>"
    )
    return prompt, str(t_val), actual_depths[:hops], {
        "chain": t_vars,
        "value": t_val,
    }


def _make_agg_qa(rng: random.Random, item_idx: int, n_paras: int) -> tuple[str, str, list[float], dict]:
    """3 scattered latency entries for target service + 12 distractors; allows brief listing before FINAL:."""
    svcs = list(SERVICES)
    rng.shuffle(svcs)
    target_svc = svcs[0]
    distractor_svcs = svcs[1:7]

    t_vals = [rng.randint(21, 79) * 5 for _ in range(3)]
    expected_sum = sum(t_vals)
    shift = (item_idx % 5) * 0.035
    t_deps = [round(0.08 + shift, 3), round(0.43 + shift, 3), round(0.78 + shift, 3)]

    inserts: list[tuple[float, str]] = []
    for val, dep in zip(t_vals, t_deps):
        inc_id = rng.randint(1000, 9999)
        reg = rng.choice(REGIONS)
        inserts.append((dep, f"[PERF-LOG #{inc_id}] Service: {target_svc} | Region: {reg} | Added latency: {val} ms"))

    for i in range(12):
        dep = round(0.03 + i * (0.94 / 12), 4)
        svc = distractor_svcs[i % len(distractor_svcs)]
        val = rng.randint(21, 79) * 5
        inc_id = rng.randint(1000, 9999)
        reg = rng.choice(REGIONS)
        inserts.append((dep, f"[PERF-LOG #{inc_id}] Service: {svc} | Region: {reg} | Added latency: {val} ms"))

    body, actual_depths = _assemble_with_inserts(rng, inserts, n_paras)
    prompt = (
        "Below is an operations log containing scattered [PERF-LOG] entries.\n\n"
        f"{body}\n\n"
        f"Question: Find EVERY [PERF-LOG] entry for service {target_svc} (there are multiple entries across the log) "
        "and sum their Added latency values in ms.\n"
        "Briefly list each matching entry's latency value, show the addition, and end with a final line in the exact format:\n"
        "FINAL: <integer>"
    )
    return prompt, str(expected_sum), actual_depths[:3], {
        "service": target_svc,
        "values": t_vals,
        "sum": expected_sum,
    }


def generate_item(
    task: str,
    item_idx: int,
    target_tokens: int,
    tokens_per_para: float = 68.0,
    tokenize_fn: Callable[[str], int] | None = None,
    max_tokens_allowed: int | None = None,
) -> BenchItem:
    """Build one deterministic item calibrated to target_tokens."""
    seed_bytes = hashlib.sha256(f"kv-long-v2:{task}:{target_tokens}:{item_idx}".encode()).digest()
    seed_int = int.from_bytes(seed_bytes[:8], "big")

    builders = {
        "mk_niah": _make_mk_niah,
        "var_track": _make_var_track,
        "agg_qa": _make_agg_qa,
    }
    builder = builders[task]

    overhead = 980 if task == "mk_niah" else (580 if task == "var_track" else 440)
    n_paras = max(10, int((target_tokens - overhead) / tokens_per_para))

    for _ in range(4):
        rng = random.Random(seed_int)
        prompt, expected, depths, meta = builder(rng, item_idx, n_paras)
        if tokenize_fn is None:
            break
        toks = tokenize_fn(prompt)
        limit = max_tokens_allowed or (target_tokens + 400)
        if abs(toks - target_tokens) <= max(350, int(0.05 * target_tokens)) and toks <= limit:
            meta["calibrated_tokens"] = toks
            break
        ratio = (target_tokens - 150) / max(1, toks)
        new_paras = max(5, int(n_paras * ratio))
        if new_paras == n_paras:
            if toks > limit:
                new_paras = max(5, n_paras - max(1, (toks - limit) // 50))
            else:
                meta["calibrated_tokens"] = toks
                break
        n_paras = new_paras
    else:
        if tokenize_fn is not None:
            meta["calibrated_tokens"] = tokenize_fn(prompt)

    return BenchItem(
        task=task,
        item_idx=item_idx,
        target_tokens=target_tokens,
        prompt=prompt,
        expected=expected,
        depths=depths,
        meta=meta,
    )


def _extract_final_segment(reply: str) -> str:
    clean = re.sub(r"[`*_]", "", (reply or "")).strip()
    m = list(re.finditer(r"FINAL\s*:\s*(.+)", clean, flags=re.IGNORECASE))
    if m:
        return m[-1].group(1).strip()
    # Fallback to last non-empty line
    lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def grade_reply(task: str, expected: str, reply: str, meta: dict) -> dict:
    """Strict, unambiguous automated grading on the FINAL: line."""
    seg = _extract_final_segment(reply)

    if task == "mk_niah":
        exp_toks = meta["expected_tokens"]
        upper = seg.upper()
        found = [bool(re.search(rf"\b{re.escape(t)}\b", upper)) for t in exp_toks]
        exact = all(found)
        return {
            "correct": exact,
            "partial": round(sum(found) / len(exp_toks), 4),
            "parsed": seg[:100],
        }

    if task in ("var_track", "agg_qa"):
        nums = re.findall(r"\b\d[\d,]*\b", seg)
        norm_nums = [n.replace(",", "") for n in nums]
        parsed = norm_nums[-1] if norm_nums else ""
        correct = parsed == expected
        return {
            "correct": correct,
            "partial": 1.0 if correct else 0.0,
            "parsed": parsed,
        }

    raise ValueError(f"Unknown task: {task}")


if __name__ == "__main__":
    for tlen in (7200, 30500, 62000):
        for task in ("mk_niah", "var_track", "agg_qa"):
            item = generate_item(task, 0, tlen)
            g_ok = grade_reply(task, item.expected, f"Step 1...\nFINAL: {item.expected}", item.meta)
            g_bad = grade_reply(task, item.expected, "FINAL: 00000", item.meta)
            assert g_ok["correct"] and not g_bad["correct"], (task, g_ok, g_bad)
            print(f"OK {task:10s} target={tlen:5d} chars={len(item.prompt):6d} depths={item.depths} exp={item.expected}")
