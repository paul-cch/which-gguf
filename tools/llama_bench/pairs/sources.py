"""Read the six fixed CC BY 4.0 sources. No model or prompt data is needed."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT / "data/llama-bench-pairs"
WEB = ROOT / "docs/llama-bench/results"
PINS = DATA / "sources.json"
MISSING = "Unreported"
LICENSE = "https://creativecommons.org/licenses/by/4.0/"


def check(ok, why="Unexpected input. Check the dataset revision and format."):
    if not ok:
        raise ValueError(why)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def sources():
    check(
        digest(PINS.read_bytes())
        == "62f4e25cd7b222c743dc4e295704a559b74d428e0fec0891844a8b9389fd7325",
        "The source manifest differs from the original release.",
    )
    meta = json.loads(PINS.read_bytes())
    check(set(meta) == {"hussain", "advisor", "ultra", "nano", "lfm", "qwen"})
    for item in meta.values():
        check(item["license_url"] == LICENSE and item["license"] == "CC BY 4.0")
        check(re.fullmatch(r"[\w.-]+/[\w.-]+", item["repo"]))
        check(re.fullmatch(r"[a-f0-9]{40}", item["revision"]))
        check(
            item["source"]
            == f"https://huggingface.co/datasets/{item['repo']}/tree/{item['revision']}"
        )
        for path, sha in item["files"].items():
            check(".." not in path and re.fullmatch(r"[\w.-][\w./-]+", path))
            check(re.fullmatch("[a-f0-9]{64}", sha))
    return meta


def fetch(inputs):
    """Populate a new folder. Resolve only the pinned data files, anonymously."""
    from huggingface_hub import hf_hub_download

    inputs.mkdir(parents=True, exist_ok=False)
    for key, source in sources().items():
        for path, sha in source["files"].items():
            cached = hf_hub_download(
                repo_type="dataset",
                repo_id=source["repo"],
                revision=source["revision"],
                filename=path,
                token=False,
            )
            body = Path(cached).read_bytes()
            check(digest(body) == sha, f"Source mismatch for {key}/{path}")
            target = inputs / key / path
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as file:
                file.write(body)


def load(inputs, meta):
    result = {}
    for key, src in meta.items():
        result[key] = {}
        for path, sha in src["files"].items():
            raw = (inputs / key / path).read_bytes()
            check(digest(raw) == sha, f"Unexpected bytes in {key}/{path}")
            result[key][path] = raw.decode("utf-8-sig")
    return result


def table(text):
    stream = csv.DictReader(io.StringIO(text, newline=""), strict=True)
    check(stream.fieldnames and len(set(stream.fieldnames)) == len(stream.fieldnames))
    rows = list(stream)
    check(all(None not in row and None not in row.values() for row in rows))
    return rows


def hussain(files):
    path = "data/measurements.csv"
    rows = table(files[path])
    check(len(rows) == 219)
    for i, x in enumerate(rows, 1):
        if x["engine"] != "llama.cpp" or x["repeats"] != "3":
            continue
        check(x["gen_tokens"] == "128" and x["prompt_tokens"] == "512")
        check(x["concurrency"] == x["gpu_count"] == "1")
        ngl, moe = int(x["n_gpu_layers"]), int(x["n_cpu_moe"])
        if moe:
            check(f"--n-cpu-moe {moe})" in x["notes"])
        elif ngl < 99:
            check(x["notes"] == f"{ngl} layers on the GPU, the rest on the CPU")
        else:
            check(not x["notes"])
        check(x["flash_attn"] in ("1", "-1"))
        kc = x["kv_cache"]
        check((x["flash_attn"] == "1") == bool(kc))
        peak = int(x["peak_vram_mib"]) if x["peak_vram_mib"] else None
        check(not peak or x["backend"] == "CUDA")
        yield {
            "run_id": f"k{i:03}",
            "source": "hussain",
            "input_file": path,
            "record": i,
            "date": x["retrieved"],
            "device": x["hardware"],
            "backend": x["backend"],
            "cpu": x["cpu"],
            "host_ram_gib": None,
            "driver": None,
            "build": x["engine_version"],
            "threads": int(x["threads"]),
            "batch": None,
            "ubatch": None,
            "flash_attention": "on" if kc else "auto",
            "params_b": float(x["params_b"]),
            "model": {"Qwen3.8-27B": "Qwen3.8 27B", "gpt-oss-20b": "gpt-oss 20B"}.get(
                x["model"], x["model"]
            ),
            "repo": x["gguf_repo"],
            "revision": None,
            "filename": x["model_raw"],
            "quant": x["quant"],
            "depth": int(x["context_depth"]),
            "kv": kc or MISSING,
            "cpu_moe": moe,
            "gpu_layers": ngl,
            "generation": 128,
            "repeats": 3,
            "tps": float(x["tg_tps"]),
            "sd": float(x["tg_stddev"]),
            "peak_vram_mib": peak,
            "timings": False,
            "raw_file": None,
        }


# Some GPU-layer flags are 99 even when experts are in RAM. The CSV puts
# --n-cpu-moe and rented host details in notes, outside the settings columns.
SYSTEM = re.compile(
    r"own run, llama-bench from llama\.cpp b11658 \(commit 3e4dfa8f3\), CUDA 12\.8 build, "
    r"driver ([\d.]+), vast\.ai, CPU (.+?), RAM (\d+) GiB; llama-bench model_type '.+?'; "
    r"-r 3; (GPU 0 only|2 GPUs, llama\.cpp layer split \(default\)); GGUF ([^;]+); "
    r"pp stddev [\d.]+; tg stddev ([\d.]+)"
    r"(?:; MoE expert offload: --n-cpu-moe (\d+) \(expert tensors of the first \7 layers in system RAM\); excluded from site medians)?"
)


def advisor(files):
    for dual in (False, True):
        path = "own_measurements_multigpu.csv" if dual else "own_measurements.csv"
        rows = table(files[path])
        check(len(rows) == (21 if dual else 624))
        for i, x in enumerate(rows, 1):
            if "Strata" in x["notes"]:
                continue
            check(x.get("engine", "llama.cpp") == "llama.cpp")
            check(x["pp_n"] == x["ubatch"] == "512" and x["tg_n"] == "128")
            check(x["device_count"] == str(2 if dual else 1))
            check(x["build"] == "3e4dfa8f3" and x["build_num"] == "11658")
            check(
                x["backend"] == "CUDA"
                and x["fa"] == "1"
                and x["ngl"] == "99"
                and x["n_samples"] == "3"
            )
            notes = re.sub(
                r"; HIGH VARIANCE in (pp|tg) \(>10% of mean\)", "", x["notes"]
            )
            match = SYSTEM.fullmatch(notes)
            check(match, f"Review notes in {path} data row {i}")
            driver, cpu, ram, selected, gguf, sd, moe = match.groups()
            check(dual == selected.startswith("2 GPUs,"))
            owner, slug, name = gguf.split("/", 2)
            check(name.endswith(".gguf") and x["quant"] in name)
            device = x["device_raw"].removeprefix("NVIDIA ").removeprefix("GeForce ")
            if dual:
                device = "2 × " + device
            yield {
                "run_id": f"{'d' if dual else 'a'}{i:03}",
                "source": "advisor",
                "input_file": path,
                "record": i,
                "date": x["date"],
                "device": device,
                "backend": x["backend"],
                "cpu": cpu,
                "host_ram_gib": int(ram),
                "driver": driver,
                "build": "b11658",
                "threads": int(x["threads"]),
                "batch": None,
                "ubatch": int(x["ubatch"]),
                "flash_attention": "on",
                "model": x["model"],
                "params_b": float(x["params_b"]),
                "repo": f"{owner}/{slug}",
                "revision": None,
                "filename": name.rsplit("/", 1)[-1],
                "quant": "UD-" + x["quant"]
                if name.endswith("-UD-" + x["quant"] + ".gguf")
                else x["quant"],
                "depth": int(x["depth"]),
                "kv": MISSING,
                "cpu_moe": int(moe or 0),
                "gpu_layers": int(x["ngl"]),
                "generation": 128,
                "repeats": 3,
                "tps": float(x["tg_tps"]),
                "sd": float(sd),
                "peak_vram_mib": None,
                "timings": False,
                "raw_file": None,
            }


def checked_metal(x):
    """Check original llama-bench timings before accepting a published summary."""
    check(
        x["backends"] == "MTL,BLAS" and x["cpu_info"] == "Accelerate, " + x["gpu_info"]
    )
    check(x["type_k"] == x["type_v"] and x["type_k"] in ("f16", "q8_0"))
    check(x["n_prompt"] == 0 and x["n_gen"] in (128, 256))
    check(x["flash_attn"] in (-1, 1) and x["n_cpu_moe"] == 0)
    check(x["n_batch"] == 2048 and x["n_gpu_layers"] in (-1, 99))
    check(x["devices"] == "auto" and x["tensor_buft_overrides"] == "none")
    check(x["fit_target"] == 0 and not x["no_kv_offload"] and x["repack"])
    check(len(x["samples_ns"]) == len(x["samples_ts"]) == 3)
    speeds = [x["n_gen"] * 1e9 / ns for ns in x["samples_ns"]]
    for exact, printed in zip(speeds, x["samples_ts"], strict=True):
        check(math.isclose(exact, printed, rel_tol=5.1e-6), "Run speed differs")
    for get, key in [(statistics.mean, "avg_ts"), (statistics.stdev, "stddev_ts")]:
        check(abs(get(speeds) - x[key]) < 0.00000051, f"Mismatched {key}")
    return {
        "device": x["gpu_info"],
        "params_b": x["model_n_params"] / 1e9,
        "backend": "Metal",
        "cpu": x["gpu_info"],
        "driver": None,
        "build": x["build_commit"],
        "threads": x["n_threads"],
        "batch": x["n_batch"],
        "ubatch": x["n_ubatch"],
        "flash_attention": "on" if x["flash_attn"] == 1 else "auto",
        "filename": Path(x["model_filename"]).name,
        "depth": x["n_depth"],
        "kv": x["type_k"],
        "cpu_moe": 0,
        "gpu_layers": x["n_gpu_layers"],
        "generation": x["n_gen"],
        "repeats": 3,
        "tps": x["avg_ts"],
        "sd": x["stddev_ts"],
        "peak_vram_mib": None,
        "timings": True,
        "load_mode": x["load_mode"],
    }


def ultra(files):
    path = "results_long.jsonl"
    rows = [json.loads(v) for v in files[path].splitlines()]
    check(len(rows) == 192)
    seen = set()
    for i, x in enumerate(rows, 1):
        if x["runtime"] != "llama.cpp":
            continue
        check(not x.get("warning") and not x.get("error"))
        check(
            x["chip"] == "Apple M5 Ultra"
            and x["gpu_cores"] == 80
            and x["memory_gb"] == 256
        )
        ref = x["pass_b"]["raw_output"]
        check(ref not in seen and ref in files)
        seen.add(ref)
        prompt, gen = (json.loads(v) for v in files[ref].splitlines())
        check(
            prompt["n_prompt"] == 2048
            and prompt["n_gen"] == 0
            and gen["build_commit"] == "9125a2ebe"
        )
        check(x["depth"] == x["decode_depth"] == gen["n_depth"] == prompt["n_depth"])
        detail = checked_metal(gen)
        check(
            x["trials"] == detail["repeats"]
            and x["generated_tokens"] == detail["generation"]
        )
        check(x["file"] == detail["filename"] and x["chip"] == detail["device"])
        check(x["kv_type"] == detail["kv"] and x["n_ubatch"] == detail["ubatch"])
        check(x["decode_tps"] == detail["tps"] and x["decode_tps_std"] == detail["sd"])
        check(x["samples_decode"] == gen["samples_ts"])
        yield {
            "run_id": f"u{i:03}",
            "source": "ultra",
            "input_file": path,
            "record": i,
            "date": x["date"],
            "host_ram_gib": 256,
            "model": x["model"],
            "repo": x["weights"],
            "revision": x["revision"],
            "quant": x["quant"],
            "raw_file": ref,
            **detail,
        }
    check(len(seen) == 96)


PRO = {
    "nano": [
        (
            "n4",
            "raw/gguf-Q4_K_M.json",
            "Nanbeige4.3 3B",
            "Nanbeige/Nanbeige4.3-3B-GGUF",
            "Q4_K_M",
        ),
        (
            "n8",
            "raw/gguf-Q8_0.json",
            "Nanbeige4.3 3B",
            "Nanbeige/Nanbeige4.3-3B-GGUF",
            "Q8_0",
        ),
    ],
    "lfm": [
        (
            "l",
            "raw/llama-bench/q4km_depth.json",
            "LFM3-1.7B",
            "LiquidAI/LFM3-1.7B-GGUF",
            "Q4_K_M",
        ),
    ],
    "qwen": [
        (
            "qb",
            "llamabench/llama-bench-base-llamabench-tg.json",
            "Qwen3.8 27B",
            "ggml-org/Qwen3.8-27B-GGUF",
            "Q8_0",
        ),
        (
            "qm",
            "llamabench/llama-bench-merged-llamabench-tg.json",
            "Qwen3.8 27B Pi merge",
            None,
            "Q8_0",
        ),
    ],
}


def pro(key, files):
    for slug, path, model, repo, quant in PRO[key]:
        obj = json.loads(files[path])
        records = obj["runs"]["tg"]["data"] if key == "nano" else obj
        for i, x in enumerate(records, 1):
            detail = checked_metal(x)
            check(x["gpu_info"] == "Apple M5 Pro" and x["build_commit"] == "eb7818c")
            check(
                quant in detail["filename"]
                and ("merged" in detail["filename"]) == (slug == "qm")
            )
            yield {
                "run_id": f"{slug}{i:03}",
                "source": key,
                "input_file": path,
                "record": i,
                "date": x["test_time"][:10],
                "host_ram_gib": 64,
                "model": model,
                "repo": repo,
                "revision": None,
                "quant": quant,
                "raw_file": path,
                **detail,
            }


def measurements(files):
    rows = [
        *hussain(files["hussain"]),
        *advisor(files["advisor"]),
        *ultra(files["ultra"]),
    ]
    for key in PRO:
        rows.extend(pro(key, files[key]))
    for x in rows:
        x.setdefault("load_mode", None)
        x["high_spread"] = x["sd"] > x["tps"] * 0.1
        check(0 < x["params_b"] < 1000)
        check(x["repeats"] == 3 and x["generation"] in (128, 256))
        check(0 < x["tps"] < 10000 and 0 <= x["sd"] < 10000)
        check(x["quant"] in x["filename"] and "/" not in x["filename"])
        check(x["repo"] is None or re.fullmatch(r"[\w.-]+/[\w.-]+", x["repo"]))
        check(x["revision"] is None or re.fullmatch("[a-f0-9]{40}", x["revision"]))
        check(x["kv"] in (MISSING, "f16", "q8_0", "q4_0"))
    check(len(rows) == len({x["run_id"] for x in rows}) == 947)
    check(all(set(x) == set(rows[0]) for x in rows))
    return rows
