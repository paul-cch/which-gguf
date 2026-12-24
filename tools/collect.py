"""Plan public GGUFs from bounded HTTP prefixes. Never run or publish model code."""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from urllib.parse import quote

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("WORKDIR", ROOT / ".work")).resolve()
PLANNER = WORK / "planner"
SOURCES = ROOT / "data/sources.tsv"
HUB = "https://huggingface.co"
MIB = 1024**2
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "which-gguf/1.0 (+https://github.com/paul-cch/which-gguf)"})
SESSION.mount(
    "https://",
    HTTPAdapter(
        max_retries=Retry(
            total=3,
            backoff_factor=2,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods={"GET"},
            respect_retry_after_header=True,
        )
    ),
)
PART = re.compile(r"-(\d{5})-of-(\d{5})$")
QUANT = re.compile(
    r"(?:^|[._-])((?:(?:UD|QAD|INT4)-)?(?:[IT]?Q\d_[A-Z0-9_]+|B?FP?16|F32|(?:MX|NV)FP4(?:_MOE)?))(?:-split)?$",
    re.IGNORECASE,
)
EXTRA = re.compile(
    r"mmproj|mtp|eagle|dflash|dspark|vision|draft|embedding|clip|vocoder|projector|imatrix", re.IGNORECASE
)


def safe_path(s: str) -> bool:
    return all(re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", part) for part in s.split("/"))


def manifest(source):
    repo, rev = source["repo"], source["revision"]
    if not safe_path(repo) or repo.count("/") != 1 or not re.fullmatch("[a-f0-9]{40}", rev):
        raise ValueError("Invalid source")
    path = WORK / "inventory" / (repo.replace("/", "--") + ".json")
    meta = json.loads(path.read_text()) if path.exists() else {}
    if meta.get("sha") != rev:
        response = SESSION.get(
            f"{HUB}/api/models/{repo}/revision/{rev}", params={"blobs": "true"}, timeout=30
        )
        response.raise_for_status()
        result = response.json()
        meta = {k: result[k] for k in ("id", "gated", "private", "sha", "siblings")}
        path.write_text(json.dumps(meta))
    if meta["id"] != repo or meta["sha"] != rev or meta["gated"] or meta["private"]:
        raise ValueError("Source must be public, ungated and pinned")
    return meta["siblings"]


def variants(files):
    """Pick complete sets only. Prefer a single-file release over legacy shards."""
    groups = {}
    if any(f["rfilename"] == "preset.ini" for f in files):
        return  # llama.cpp gives this file priority over explicit file selection
    for f in files:
        name = f["rfilename"]
        if not name.endswith(".gguf") or EXTRA.search(name) or not safe_path(name):
            continue
        stem = name[:-5]
        part = PART.search(stem)
        i, n = map(int, part.groups()) if part else (1, 1)
        prefix = PART.sub("", stem)
        suffix = QUANT.search(Path(prefix).name)
        if not suffix or not 1 <= i <= n <= 64:
            continue
        q = suffix.group(1).upper()
        if q in {"Q4_0_4_4", "Q4_0_4_8", "Q4_0_8_8"}:
            continue  # these retired on-disk layouts are no longer supported
        oid = f.get("lfs", {}).get("sha256", "")
        if not re.fullmatch("[a-f0-9]{64}", oid) or not 0 < f["size"] < 2**40:
            continue
        groups.setdefault((q, prefix, n), {})[i] = {"path": name, "bytes": f["size"], "sha256": oid}
    selected = {}
    for (q, prefix, n), parts in sorted(groups.items(), key=lambda item: (item[0][2], item[0][1])):
        if len(parts) == n and q not in selected:
            selected[q] = [parts[i] for i in range(1, n + 1)]
    for q, parts in selected.items():
        yield {"quant": q, "files": parts}


def command(*args):
    # A model header is external input. Bound memory, CPU time and core dumps.
    cap = 1536 * MIB if args[0] == "--header" else 4096 * MIB
    return ["prlimit", f"--as={cap}", "--cpu=60", "--core=0", "--", str(PLANNER), *map(str, args)]


def fetch_header(source, part, *, max_prefix=32 * MIB, read_timeout=45):
    key = part["sha256"]
    cache = WORK / "headers" / key
    if cache.exists():
        return cache
    size = part["bytes"]
    if not 24 <= max_prefix <= 32 * MIB:
        raise ValueError("Invalid prefix limit")
    end = min(size, max_prefix) - 1
    url = f"{HUB}/{source['repo']}/resolve/{source['revision']}/{quote(part['path'])}"
    with SESSION.get(
        url,
        headers={"Range": f"bytes=0-{end}", "Accept-Encoding": "identity"},
        timeout=(15, read_timeout),
        stream=True,
    ) as resp:
        if resp.status_code != 206 or resp.headers.get("Content-Range") != f"bytes 0-{end}/{size}":
            raise ValueError(f"Unexpected byte range (HTTP {resp.status_code})")
        temp = cache.with_suffix(f".{os.getpid()}.part")
        try:
            with (
                temp.open("wb") as out,
                subprocess.Popen(
                    command("--header", size),
                    stdin=subprocess.PIPE,
                    stdout=out,
                    stderr=subprocess.DEVNULL,
                ) as parser,
            ):
                try:
                    for chunk in resp.iter_content(64 * 1024):
                        parser.stdin.write(chunk)
                except BrokenPipeError:
                    pass  # The native reader closes the pipe after the last tensor descriptor.
                finally:
                    with contextlib.suppress(BrokenPipeError):
                        parser.stdin.close()
                if parser.wait(timeout=45) != 0:
                    raise ValueError(f"GGUF prefix rejected ({parser.returncode})")
            if not 24 <= temp.stat().st_size <= 32 * MIB:
                raise ValueError("Bad header length")
            temp.replace(cache)
        finally:
            temp.unlink(missing_ok=True)
    return cache


def prepare(source, variant, dest):
    for part in variant["files"]:
        prefix = fetch_header(source, part)
        # Some publishers provide a shared table under its own name. Only
        # the temporary sparse copy needs the standard second-shard name.
        local = dest / Path(part.get("local_name", part["path"])).name
        shutil.copyfile(prefix, local)
        with local.open("r+b") as output:
            output.truncate(part["bytes"])  # sparse file, no weight data
    return dest / Path(variant["files"][0]["path"]).name


def parse_plan(stdout):
    meta, *lines = stdout.strip().splitlines()
    arch, limit, params, layers, lazy = meta.split()
    if not re.fullmatch(r"[a-z0-9_-]+", arch):
        raise ValueError("Invalid architecture")
    rows = []
    for line in lines:
        cache, *values = line.split()
        ctx, model, state, compute, repack = map(int, values)
        if (
            cache not in {"f16", "q8_0", "q4_0"}
            or ctx < 2048
            or ctx > int(limit)
            or ctx & (ctx - 1)
            or not 0 <= repack <= model
            or min(model, compute) <= 0
            or state < 0
        ):
            raise ValueError("Invalid planner output")
        rows.append([cache, ctx, model, state, compute, repack])
    if not rows or len({(r[0], r[1]) for r in rows}) != len(rows):
        raise ValueError("Empty or duplicate plan")
    return {
        "architecture": arch,
        "context_limit": int(limit),
        "parameters": int(params),
        "layers": int(layers),
        "lazy_bytes": int(lazy),
        "plans": rows,
    }


def profile(job):
    source, variant = job
    label = source["repo"] + " " + variant["quant"]
    identity = "|".join(f["sha256"] for f in variant["files"])
    digest = hashlib.sha256(identity.encode()).hexdigest()
    dest = WORK / "plans" / (digest + ".json")
    if dest.exists():
        return label, "cached"
    try:
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            first = prepare(source, variant, Path(tmp))
            args = [first]
            if variant.get("ple"):
                table = variant["files"][-1]
                if table["path"] != variant["ple"] or "local_name" in table:
                    raise ValueError("Invalid external table")
                args = ["--ple", first, Path(tmp) / Path(table["path"]).name]
            proc = subprocess.run(
                command(*args),
                check=False,
                capture_output=True,
                timeout=90,
                env={**os.environ, "OMP_NUM_THREADS": "2"},
            )
            if proc.returncode:
                raise ValueError(f"Planner failed ({proc.returncode})")
            result = parse_plan(proc.stdout.decode())
            temp = dest.with_suffix(f".{os.getpid()}.part")
            temp.write_text(json.dumps(result, separators=(",", ":")))
            temp.replace(dest)
            return label, str(len(result["plans"]))
    except (OSError, ValueError, subprocess.SubprocessError) as err:
        reason = str(err) if type(err) is ValueError else type(err).__name__
        return label, "ERROR " + reason[:100]


def sources():
    with SOURCES.open(newline="") as file:
        return list(csv.DictReader(file, delimiter="\t"))


def jobs():
    popular = ["Q4_K_M", "UD-Q4_K_M", "UD-Q4_K_XL", "Q8_0", "Q6_K", "Q5_K_M", "Q4_0", "Q3_K_M"]
    with (ROOT / "data/exclusions.tsv").open(newline="") as file:
        excluded = {
            (x["repo"], x["revision"], x["quant"]) for x in csv.DictReader(file, delimiter="\t")
        }
    for source in sources():
        files = manifest(source)
        for variant in sorted(
            variants(files),
            key=lambda v: popular.index(v["quant"]) if v["quant"] in popular else 100,
        ):
            if (source["repo"], source["revision"], variant["quant"]) not in excluded:
                yield source, variant


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--match", default="", help="Only profile repositories containing this text"
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=1, choices=[1, 2, 3, 4])
    args = parser.parse_args()
    for folder in ("inventory", "plans", "headers"):
        (WORK / folder).mkdir(parents=True, exist_ok=True)
    queue = [job for job in jobs() if args.match.lower() in job[0]["repo"].lower()][: args.limit]
    print(f"Planning {len(queue)} variants", flush=True)
    failures = 0
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (name, status) in enumerate(pool.map(profile, queue), 1):
            failures += status.startswith("ERROR")
            print(f"{i}/{len(queue)} {name} {status}", flush=True)
    print(f"{len(queue) - failures} successful, {failures} excluded")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
