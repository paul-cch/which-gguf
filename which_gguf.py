#!/usr/bin/env python3
"""Find GGUF files within a memory budget. Only the public index is downloaded."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path
from urllib.error import URLError
from urllib.parse import unquote, urlencode, urlsplit
from urllib.request import urlopen
from zipfile import ZipFile
from zipimport import zipimporter

DATA_VERSION = "v1.0.0"
METAL_VERSION = "v1.8.0"
METAL_SHA = "07874f2770741099f34a461149a4797d193e58a732f153b47bbdfaeaea2fa24e"
VISION_VERSION = "v1.4.0"
MTP_VERSION = "v1.5.1"
MTP_SHA = "455b7ca776ffb3a244d71402537d00d5bd9a0f8b5e10b743bedd3902179580f5"
VISION_SHA = "0c184077823de68804747dcfe4597320761cc496a4d856c5f538f8590b6adda5"
INDEX_SHA = "305815088bd9d4238961e9e04bcb4b797db9a8fbd60a016f5d90638f853e7be8"
HUB = "https://huggingface.co/datasets/paulccg/which-gguf/resolve"
APP = "https://paulccg-which-gguf.static.hf.space/"
GIB = 1 << 30
MAX_INDEX = 8 * 1024**2
ORDER = [
    "Q4_K_M",
    "UD-Q4_K_M",
    "UD-Q4_K_XL",
    "Q4_K",
    "INT4-Q4_K",
    "Q4_0",
    "QAD-Q4_0",
    "MXFP4",
    "MXFP4_MOE",
    "NVFP4",
    "IQ4_XS",
    "IQ4_NL",
    "Q5_K_M",
    "UD-Q5_K_XL",
    "UD-Q5_K_M",
    "Q6_K",
    "UD-Q6_K",
    "UD-Q6_K_XL",
    "Q8_0",
    "UD-Q8_K_XL",
    "Q3_K_M",
    "UD-Q3_K_XL",
    "Q2_K",
    "UD-Q2_K_XL",
]


def verified(blob, expected=INDEX_SHA, *, schema=1):
    if hashlib.sha256(blob).hexdigest() != expected:
        raise ValueError(
            "The index does not match this release. Get a fresh copy from the project."
        )
    if blob.startswith(b"\x1f\x8b"):
        blob = gzip.decompress(blob)
    data = json.loads(blob)
    if data["schema"] != schema:
        raise ValueError("Unsupported index format")
    return data


def load_index(offline=False, *, vision=False, mtp=False):
    name, version, expected = (
        ("vision.json", VISION_VERSION, VISION_SHA)
        if vision
        else ("catalog.json", DATA_VERSION, INDEX_SHA)
    )
    if mtp:
        name, version, expected = "mtp/plans.json", MTP_VERSION, MTP_SHA
    return load_verified(name, expected, f"{HUB}/{version}/{name}", offline)


def load_verified(name, expected, url, offline, *, schema=1):
    """Use a bundled or cached index if available. Validate before caching a download."""
    if __spec__ and isinstance(__spec__.loader, zipimporter):
        with ZipFile(__spec__.loader.archive) as archive:
            path = "docs/" + name
            if path in archive.namelist():
                with archive.open(path) as stream:
                    return verified(stream.read(MAX_INDEX), expected, schema=schema)
    local = Path(__file__).resolve().parent / "docs" / name
    cache = (
        Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "which-gguf"
    )
    cached = cache / f"{expected}.json"
    for path in (local, cached):
        if path.is_file():
            with path.open("rb") as stream:
                return verified(stream.read(MAX_INDEX), expected, schema=schema)
    if offline:
        raise ValueError(
            f"No cached {name}. Run once online or use the full repository."
        )
    with urlopen(url, timeout=25) as response:
        blob = response.read(MAX_INDEX)
    data = verified(blob, expected, schema=schema)
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(blob)
            stream.close()
            tmp.replace(cached)
        finally:
            tmp.unlink(missing_ok=True)
    return data


def context(value):
    raw = value.lower()
    n = int(raw[:-1]) * 1024 if raw.endswith("k") else int(raw)
    if n not in [2048 << i for i in range(8)]:
        raise argparse.ArgumentTypeError(
            "choose 2K, 4K, 8K, 16K, 32K, 64K, 128K or 256K"
        )
    return n


def normalized(value):
    return re.sub(r"[-_ /.:]", "", value.lower())


def hub_link(text):
    """Parse a model URL locally. Never forward its query, credentials or fragment."""
    value = text.strip()
    if "://" not in value:
        return None
    invalid = "Use a public HTTPS Hugging Face model link or hf:// model URI."
    if len(value) > 4096 or any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise ValueError(invalid)
    if value.startswith("hf://"):
        # Only the model and pinned-file subset used by this offline catalog.
        parts = value[5:].removeprefix("models/").removesuffix("/").split("/")
        if len(parts) < 2 or parts[0].lower() in (
            "buckets",
            "datasets",
            "spaces",
            "models",
        ):
            raise ValueError(invalid)
        parts[1], sep, rev = parts[1].partition("@")
        if sep and not re.fullmatch(r"main|[0-9a-f]{40}", rev):
            raise ValueError(invalid)
        if not all(re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", p) for p in parts):
            raise ValueError(invalid)
        path = "/".join(parts[2:])
        if path and not path.lower().endswith(".gguf"):
            raise ValueError(invalid)
        return "/".join(parts[:2]), rev or "main", path or None, None
    try:
        url = urlsplit(value)
        parts = (
            unquote(url.path, errors="strict")
            .removeprefix("/")
            .removesuffix("/")
            .split("/")
        )
    except (ValueError, UnicodeError):
        raise ValueError(invalid) from None
    if (
        url.scheme != "https"
        or url.netloc.lower() not in ("huggingface.co", "www.huggingface.co", "hf.co")
        or len(parts) < 2
        or parts[0].lower() in ("spaces", "datasets", "buckets")
    ):
        raise ValueError(invalid)
    # Accept the repository:LABEL shorthand that the hf extension also supports.
    label = None
    if len(parts) == 2 and ":" in parts[1]:
        parts[1], _, label = parts[1].partition(":")
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", label):
            raise ValueError(invalid)
    if not all(re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", p) for p in parts):
        raise ValueError(invalid)
    repo = "/".join(parts[:2])
    if len(parts) == 2:
        return repo, "main", None, label
    if len(parts) == 4 and parts[2] == "tree":
        return repo, parts[3], None, None
    if (
        len(parts) >= 5
        and parts[2] in ("blob", "resolve")
        and parts[-1].lower().endswith(".gguf")
    ):
        return repo, parts[3], "/".join(parts[4:]), None
    raise ValueError(invalid)


def link_build(link, builds):
    """Find a specific file, including a split part, in an index of pinned builds."""
    repo, rev, path, label = link
    matches = [
        (name, quant)
        for name, revision, quant, files in builds
        if name.casefold() == repo.casefold()
        and rev in ("main", revision)
        and (path in files if path else label and quant.casefold() == label.casefold())
    ]
    if len(matches) != 1:
        raise ValueError(
            "No unique match for that GGUF and revision in this snapshot. "
            f"Check the public file at {APP}inspect.html"
        )
    return matches[0]


def catalog_link(index, link):
    repo, rev, path, label = link
    if path or label:
        return link_build(
            link,
            (
                (
                    src["repo"],
                    src["revision"],
                    build["quant"],
                    (f["path"] for f in build["files"]),
                )
                for src in index["sources"]
                if src["repo"].casefold() == repo.casefold()
                for build in src["variants"]
            ),
        )
    for src in index["sources"]:
        if src["repo"].casefold() == repo.casefold() and rev in (
            "main",
            src["revision"],
        ):
            return src["repo"], None
    if rev == "main":
        for src in index["sources"]:
            if (src.get("base_model") or "").casefold() == repo.casefold():
                return src["base_model"], None
    raise ValueError(
        f"No matching repository at that revision. Check the link at {APP}inspect.html"
    )


def select_link(index, args, link):
    if not link:
        return
    repo, quant = catalog_link(index, link)
    if quant and args.quant and quant.casefold() != args.quant.casefold():
        raise ValueError("The linked file and --quant specify different builds.")
    args.model = repo
    args.pinned = True
    args.quant = quant or args.quant
    # Match a base model exactly, without picking longer names containing it.
    args.link_repo = repo
    if quant:
        args.check = True


def metal_index(index, offline):
    name = "apple-metal.json.gz"
    pack = load_verified(name, METAL_SHA, f"{HUB}/{METAL_VERSION}/{name}", offline)
    if pack["catalog_sha256"] != INDEX_SHA or pack["snapshot"] != index["snapshot"]:
        raise ValueError("Metal and catalog snapshots differ.")
    return pack


def candidates(index, args, *, defer_budget=False):
    metal = metal_index(index, args.offline) if args.device == "mac" else None
    terms = [normalized(t) for t in args.model.split()]
    for source in index["sources"]:
        if getattr(args, "link_repo", None) and args.link_repo not in (
            source["repo"],
            source.get("base_model"),
        ):
            continue
        text = normalized(
            source["name"] + " " + source["repo"] + " " + source["base_model"]
        )
        if args.check and args.model.casefold() != source["repo"].casefold():
            continue
        if not args.check and not all(token in text for token in terms):
            continue
        for b in source["variants"]:
            q = b["quant"]
            if args.quant and args.quant.upper() != q:
                continue
            bits = int(re.search(r"(?:[IT]?Q|FP|BF|F)(\d+)", q)[1])
            if not args.quant and bits < args.min_bits:
                continue
            info = {}
            cpu = index["profiles"][b["profile"]]
            size = str(args.context)
            if size not in cpu[args.kv]:
                continue
            if metal:
                version, i = metal["builds"][source["repo"] + ":" + q]
                profile = metal["profiles"][i]
                d, dc, dw, dt, h, hc, hw, ht, plan_bytes, chat_bytes = profile[args.kv][size]
                mib = 2**20
                model, state, work = (d + h) * mib, (dc + hc) * mib, (dw + hw) * mib
                # Both the Metal and host self totals truncate to whole MiB.
                totals = {
                    kv: {n: (v[3] + v[7] + 2) * mib for n, v in rows.items()}
                    for kv, rows in profile.items()
                }
                info = {
                    "reference": "Apple M3",
                    "plan_bytes": plan_bytes,
                    "chat_bytes": chat_bytes,
                    "plan_minus_chat_bytes": plan_bytes - chat_bytes,
                    "llama_build": version,
                    "metal_bytes": dt * mib,
                    "host_bytes": ht * mib,
                    "rounding_bytes": totals[args.kv][size] - model - state - work,
                    "cpu_total_bytes": b["model_bytes"] + sum(cpu[args.kv][size]),
                }
                commit = metal["versions"][str(version)]
            else:
                model = b["model_bytes"]
                state, work = cpu[args.kv][size]
                totals = {
                    kv: {n: model + sum(v) for n, v in rows.items()}
                    for kv, rows in cpu.items()
                }
                commit = index["llama_cpp"]
            total = totals[args.kv][size]
            budget = round((args.memory - args.reserve) * GIB)
            spare = budget - total
            if spare < 0 and not args.check and not defer_budget:
                continue
            file = b["files"][0]["path"]
            repo, rev = source["repo"], source["revision"]
            paths = [part["path"] for part in b["files"]]
            if not all(
                re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", p)
                for name in [repo, *paths]
                for p in name.split("/")
            ) or not re.fullmatch("[0-9a-f]{40}", rev):
                raise ValueError("Invalid source path")
            if args.pinned:
                folder = f"gguf-{rev[:8]}"
                run = (
                    f"hf download {repo} {' '.join(paths)} --revision {rev} --local-dir {folder}"
                    f" && llama-cli -m {folder}/{file}"
                )
            else:
                run = f"llama-cli -hf {repo} -hff {file} --no-mmproj"
            run += (
                f" -c {args.context} -fa on -ctk {args.kv} -ctv {args.kv} -b 512 -ub 128"
                f" -ngl {'all -dev MTL0 -t 2' if metal else '0' if args.device == 'cpu' else 'auto'}"
            )
            setup = {
                "repo": repo,
                "quant": q,
                "ctx": args.context,
                "memory": args.memory,
                "reserve": args.reserve,
                "kv": args.kv,
                "device": args.device,
            }
            row = {
                **setup,
                "model": source["name"],
                "status": "over"
                if spare < 0
                else "tight"
                if spare < GIB // 2
                else "fits",
                "available_bytes": budget,
                "file_bytes": sum(f["bytes"] for f in b["files"]),
                "model_bytes": model,
                "context_bytes": state,
                "compute_bytes": work,
                **info,
                "total_bytes": total,
                "spare_bytes": spare,
                "context_limit": b["context_limit"],
                "longest_fit_tokens": max(
                    (int(n) for n, value in totals[args.kv].items() if value <= budget),
                    default=None,
                ),
                "total_bytes_by_cache": {
                    cache: windows[size] for cache, windows in totals.items() if size in windows
                },
                "snapshot": index["snapshot"],
                "llama_cpp": commit,
                "revision": rev,
                "files": b["files"],
                "command": run if spare >= 0 else None,
                "url": APP + "#" + urlencode(setup, safe="/"),
            }
            rank = ORDER.index(q) if q in ORDER else 100
            yield row, (0, rank, total) if bits >= 4 else (1, 0, -total)


def vision_candidates(index, args):
    data = load_index(args.offline, vision=True)
    if data["catalog_sha256"] != INDEX_SHA or data["snapshot"] != index["snapshot"]:
        raise ValueError("Vision and text snapshots differ.")
    by_repo = {}
    for file in data["files"]:
        if args.projector and args.projector not in (file["sha256"], file["path"]):
            continue
        if (
            str(args.image_max_tokens) not in file["choices"]
            and args.image_max_tokens != file["choices"]["0"][0]
        ):
            continue
        for repo in file["text_repos"]:
            by_repo.setdefault(repo, []).append(file)
    builds = {
        (source["repo"], build["quant"]): build
        for source in index["sources"]
        for build in source["variants"]
        if source["repo"] in by_repo
    }
    for text, rank in candidates(index, args):
        for file in by_repo.get(text["repo"], []):
            build = builds[text["repo"], text["quant"]]
            cap = (
                0
                if args.image_max_tokens == file["choices"]["0"][0]
                else args.image_max_tokens
            )
            limit, encoder, ub = file["choices"][str(cap)]
            profile = (
                index["profiles"][build["profile"]]
                if ub == 128
                else data["batches"][str(build["profile"])][str(ub)]
            )
            buffers = profile.get(args.kv, {}).get(str(args.context))
            if not buffers:
                continue
            fixed = text["model_bytes"] + encoder
            total = fixed + sum(buffers)
            budget = text["available_bytes"]
            spare = budget - total
            if spare < 0 and not args.check:
                continue
            choice = {
                k: text[k]
                for k in ("repo", "quant", "ctx", "memory", "reserve", "kv", "device")
            }
            choice.update(vision=file["sha256"], cap=cap)
            vision = {
                k: file[k] for k in ("repo", "revision", "path", "bytes", "sha256")
            }
            row = {
                **text,
                "status": "over"
                if spare < 0
                else "tight"
                if spare < GIB // 2
                else "fits",
                "total_bytes": total,
                "spare_bytes": spare,
                "file_bytes": text["file_bytes"] + file["bytes"],
                "context_bytes": buffers[0],
                "compute_bytes": buffers[1],
                "text_only_bytes": text["total_bytes"],
                "projector": vision,
                "projector_bytes": encoder,
                "vision_delta_bytes": total - text["total_bytes"],
                "image_max_tokens": limit,
                "image_max_override": cap,
                "microbatch": ub,
                "batch": max(512, ub),
                "mtmd": data["mtmd"],
                "image_may_fill_context": limit > 0 and limit + 256 > args.context,
                "longest_fit_tokens": max(
                    (
                        int(n)
                        for n, pair in profile[args.kv].items()
                        if fixed + sum(pair) <= budget
                    ),
                    default=None,
                ),
                "total_bytes_by_cache": {
                    kv: fixed + sum(windows[str(args.context)])
                    for kv, windows in profile.items()
                    if str(args.context) in windows
                },
                "url": APP + "vision.html#" + urlencode(choice, safe="/"),
            }
            row["command"] = vision_command(row) if spare >= 0 else None
            yield row, (*rank, total)


def vision_command(row):
    # Both indexes are checksum-verified. Only their filenames enter this command.
    p = row["projector"]
    files = [f["path"] for f in row["files"]]
    groups = [(row, files)]
    if (p["repo"], p["revision"]) == (row["repo"], row["revision"]):
        files.append(p["path"])
    else:
        groups.append((p, [p["path"]]))
    commands = []
    for source, paths in groups:
        rev = source["revision"]
        if (
            not re.fullmatch("[0-9a-f]{40}", rev)
            or source["repo"].count("/") != 1
            or not all(
                re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", part)
                for path in [source["repo"], *paths]
                for part in path.split("/")
            )
        ):
            raise ValueError("Invalid source path")
        commands.append(
            f"hf download {source['repo']} {' '.join(paths)} --revision {rev} --local-dir gguf-{rev[:8]}"
        )
    cap = row["image_max_override"]
    commands.append(
        f"llama-cli -m gguf-{row['revision'][:8]}/{files[0]} "
        f"--mmproj gguf-{p['revision'][:8]}/{p['path']} --fit off -ngl 0 --no-mmproj-offload "
        f"-fa on -t 2 -tb 2 -c {row['ctx']} -b {row['batch']} -ub {row['microbatch']} "
        f"-ctk {row['kv']} -ctv {row['kv']}"
        + (f" --image-max-tokens {cap}" if cap else "")
        + ' --image ./photo.jpg -p "Describe this image." -n 128 --single-turn'
    )
    return " &&\n".join(commands)


def mtp_options(parser):
    parser.add_argument(
        "--mtp",
        action="store_true",
        help="plan multi-token prediction in llama-server on CPU",
    )
    parser.add_argument(
        "--draft-max",
        type=int,
        choices=[1, 2, 4, 8],
        help="maximum MTP proposals per step (default 2, implies --mtp)",
    )
    parser.add_argument(
        "--draft-file", help="exact MTP draft path or SHA-256 (implies --mtp)"
    )


def mtp_settings(parser, args):
    args.mtp = bool(args.mtp or args.draft_file or args.draft_max)
    if args.mtp and (args.vision or args.device != "cpu"):
        parser.error(
            "MTP plans cover text-only CPU inference. Choose --mtp without --vision or GPU estimates."
        )
    args.draft_max = args.draft_max or 2


def mtp_args(row, model, draft=None):
    """The same server flags for files from the Hub or from the local cache."""
    if bool(row["draft"]) != bool(draft):
        raise ValueError("A separate draft needs both files.")
    flags = ["llama-server", "-m", model]
    if draft:
        flags.extend(["-md", draft])
    return flags + [
        "-ngl",
        "0",
        "--fit",
        "off",
        "--no-repack",
        "--no-mmproj",
        "-fa",
        "on",
        "--parallel",
        "1",
        "-t",
        "4",
        "-tb",
        "4",
        "-b",
        "512",
        "-ub",
        "128",
        "-c",
        str(row["ctx"]),
        "-ctk",
        row["kv"],
        "-ctv",
        row["kv"],
        "--no-cache-prompt",
        "--cache-ram",
        "0",
        "--spec-type",
        "draft-mtp",
        "--spec-draft-n-max",
        str(row["draft_max"]),
        "-ngld",
        "0",
        "-td",
        "4",
        "-tbd",
        "4",
        "-ctkd",
        "f16",
        "-ctvd",
        "f16",
    ]


def mtp_command(row):
    from shlex import join

    repo, rev = row["repo"], row["revision"]
    directory = "./gguf-" + rev[:10]
    paths = [part["path"] for part in row["files"]]
    if row["draft"]:
        paths.append(row["draft"]["path"])
    if (
        not re.fullmatch("[0-9a-f]{40}", rev)
        or repo.count("/") != 1
        or not all(
            re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", piece)
            for path in [repo, *paths]
            for piece in path.split("/")
        )
    ):
        raise ValueError("Invalid source path")
    download = [
        "hf",
        "download",
        repo,
        *paths,
        "--revision",
        rev,
        "--local-dir",
        directory,
    ]
    draft = directory + "/" + paths[-1] if row["draft"] else None
    run = mtp_args(row, directory + "/" + paths[0], draft)
    return join(download) + " &&\n" + join(run)


def mtp_candidates(index, args):
    data = load_index(args.offline, mtp=True)
    if (
        data["catalog_sha256"] != INDEX_SHA
        or data["snapshot"] != index["snapshot"]
        or data["llama_cpp"] != index["llama_cpp"]
    ):
        raise ValueError("MTP and text snapshots differ.")
    builds = {
        (s["repo"], s["revision"], b["quant"]): (s, b)
        for s in data["sources"]
        for b in s["builds"]
        if b["plans"]
    }
    # A single server slot allocates fewer output rows than the ordinary CLI.
    # Filtering on the CLI peak before planning these flags can hide valid fits.
    for text, rank in candidates(index, args, defer_budget=True):
        match = builds.get((text["repo"], text["revision"], text["quant"]))
        if not match:
            continue
        src, b = match
        if (
            b["files"] != text["files"]
            or b["model"] + b["cli_repack"] != text["model_bytes"]
        ):
            raise ValueError("Changed MTP target.")
        windows = [n for n in data["contexts"] if n <= b["limit"]]
        if args.context not in windows:
            continue
        files = {f["path"]: f for f in src["drafts"] if f["status"] == "planned"}
        for opt in b["plans"]:
            file = files[opt["path"]] if opt["path"] else None
            if args.draft_file and (
                not file
                or args.draft_file
                not in (file["sha256"], file["path"], *file["aliases"].split("|"))
            ):
                continue
            draft = (
                None
                if not file
                else {
                    "repo": src["repo"],
                    "revision": src["revision"],
                    **{k: file[k] for k in ("path", "bytes", "sha256")},
                }
            )
            profile = data["profiles"][opt["profile"]]

            def size(
                kv,
                ctx,
                limit,
                *,
                windows=windows,
                profile=profile,
                main=b["model"],
                draft_bytes=opt["weights"],
            ):
                i = data["caches"].index(kv) * len(windows) + windows.index(ctx)
                t, c, d, e, _ = profile[
                    i * len(data["limits"]) + data["limits"].index(limit)
                ]
                model = main + (draft_bytes if limit else 0)
                return model + t + d + max(c, e), model, t + d, max(c, e)

            total, weights, state, compute = size(args.kv, args.context, args.draft_max)
            baseline = size(args.kv, args.context, 0)[0]
            budget = text["available_bytes"]
            spare = budget - total
            if spare < 0 and not args.check:
                continue
            url = {
                k: text[k]
                for k in ("repo", "revision", "quant", "ctx", "kv", "reserve")
            }
            url.update(ram=args.memory, max=args.draft_max)
            if draft:
                url["draft"] = draft["path"]
            row = {
                **text,
                "status": "over"
                if spare < 0
                else "tight"
                if spare < GIB // 2
                else "fits",
                "model_bytes": weights,
                "context_bytes": state,
                "compute_bytes": compute,
                "total_bytes": total,
                "spare_bytes": spare,
                "file_bytes": text["file_bytes"] + (draft["bytes"] if draft else 0),
                "mtp": b["route"],
                "draft": draft,
                "draft_max": args.draft_max,
                "mtp_weights_bytes": opt["weights"],
                "mtp_off_bytes": baseline,
                "mtp_delta_bytes": total - baseline,
                "longest_fit_tokens": max(
                    (
                        n
                        for n in windows
                        if size(args.kv, n, args.draft_max)[0] <= budget
                    ),
                    default=None,
                ),
                "total_bytes_by_cache": {
                    k: size(k, args.context, args.draft_max)[0] for k in data["caches"]
                },
                "url": APP + "mtp/index.html#" + urlencode(url, safe="/"),
            }
            row["command"] = mtp_command(row) if spare >= 0 else None
            yield row, (*rank, total)


def variant_key(row):
    extra = row.get("projector") or row.get("draft") or {}
    return row["repo"], row["quant"], extra.get("sha256")


def describe_mtp(row):
    part = row["draft"]["path"] if row["draft"] else "built in"
    return f"MTP {part} · {row['mtp_delta_bytes'] / 2**20:+.1f} MiB vs off · draft max {row['draft_max']}"


def choose(index, args):
    # Source order is snapshot popularity, not a judgment of model quality.
    choices = {}
    search = (
        mtp_candidates if args.mtp else vision_candidates if args.vision else candidates
    )
    for row, rank in search(index, args):
        key = row["model"]
        if args.all:
            key = variant_key(row)
        if key not in choices or rank < choices[key][0]:
            choices[key] = (rank, row)
    rows = [r for _, r in choices.values()]
    if args.all:
        rows.sort(key=lambda r: r["total_bytes"])
    return rows[: args.limit]


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "model",
        nargs="?",
        default="",
        help="name, publisher, public Hugging Face model or GGUF file URL",
    )
    cli.add_argument(
        "-m", "--memory", type=float, required=True, help="total GiB in one memory pool"
    )
    cli.add_argument(
        "--device",
        choices=["cpu", "gpu", "mac"],
        default="cpu",
        help="Use CPU, Apple M3 Metal, or a rough GPU estimate based on CPU buffers",
    )
    cli.add_argument(
        "--reserve",
        type=float,
        help="GiB kept free for other apps and runtime overhead",
    )
    cli.add_argument(
        "-c",
        "--context",
        type=context,
        default=32768,
        help="context tokens or 2K to 256K (default 32K)",
    )
    cli.add_argument("--kv", choices=["f16", "q8_0", "q4_0"], default="f16")
    cli.add_argument(
        "--vision",
        action="store_true",
        help="include a matching image encoder in the CPU budget",
    )
    cli.add_argument(
        "--projector",
        help="select an indexed vision file by exact path or full SHA-256",
    )
    cli.add_argument(
        "--image-max-tokens",
        type=int,
        choices=[256, 512, 1024, 2048],
        help="override the default image budget where supported",
    )
    cli.add_argument("--quant", help="exact quantization, overrides --min-bits")
    cli.add_argument(
        "--check",
        action="store_true",
        help="check an exact owner/repo and --quant, including over-budget plans",
    )
    cli.add_argument(
        "--min-bits",
        type=int,
        default=4,
        choices=range(1, 17),
        metavar="N",
        help="minimum nominal bits (default 4)",
    )
    cli.add_argument(
        "--limit", type=int, default=10, help="maximum results (default 10)"
    )
    cli.add_argument(
        "--all",
        action="store_true",
        help="show more than one file per model, smallest first",
    )
    cli.add_argument(
        "--pinned",
        action="store_true",
        help="print a download command pinned to the original revision",
    )
    cli.add_argument(
        "--json",
        action="store_true",
        help="emit records including paths, commands, and links",
    )
    cli.add_argument(
        "--offline", action="store_true", help="only use bundled or cached data"
    )
    mtp_options(cli)
    args = cli.parse_args(argv)
    args.vision = bool(args.vision or args.projector or args.image_max_tokens)
    mtp_settings(cli, args)
    if args.vision and args.device != "cpu":
        cli.error("Vision plans are available for CPU memory only.")
    args.image_max_tokens = args.image_max_tokens or 0
    try:
        address = hub_link(args.model)
    except ValueError as exc:
        cli.error(str(exc))
    if args.check and not address and (not args.quant or args.model.count("/") != 1):
        cli.error("--check needs a publisher/repository and --quant LABEL.")
    if args.reserve is None and 1 <= args.memory <= 2048:
        args.reserve = min(
            math.floor(args.memory * 2) / 4, {"cpu": 3, "mac": 4, "gpu": 1}[args.device]
        )
    if not (
        1 <= args.memory <= 2048 and 0 <= args.reserve < args.memory and args.limit > 0
    ):
        cli.error(
            "Use 1–2048 GiB, a smaller non-negative reserve and a positive result limit."
        )
    if any(
        not math.isfinite(n) or not (4 * n).is_integer()
        for n in (float(args.reserve), args.memory)
    ):
        cli.error("Use increments of 0.25 GiB.")
    try:
        index = load_index(args.offline)
        try:
            select_link(index, args, address)
        except ValueError as exc:
            cli.error(str(exc))
        if args.check and not args.quant:
            cli.error("--check needs a specific file or --quant LABEL.")
        rows = choose(index, args)
    except (ValueError, OSError, URLError) as exc:
        cli.exit(1, f"Cannot load index. {exc}\n")
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0
    note = (
        "CPU plan"
        if args.device == "cpu"
        else "Apple M3 Metal + host + 2 MiB for rounding. Allow for runtime overhead"
        if args.device == "mac"
        else "Approximation from CPU buffers, GPU allocations vary"
    )
    print(
        f"{note} · {args.memory - args.reserve:g} GiB available · {args.context} tokens · {args.kv} · {index['snapshot']}"
    )
    if not rows:
        if args.mtp:
            print(
                "No matching CPU MTP plan. Check the build, draft file, context and budget."
            )
            print(APP + "mtp/index.html")
        elif args.vision:
            print(
                "No matching CPU vision plan. Check the projector, image cap, memory budget and context."
            )
            print(APP + "vision.html")
        elif args.check:
            print("No indexed plan for that repository, label, context and cache.")
            print(APP + "inspect.html")
        else:
            print(
                "No matching plan fits. Try fewer tokens, another model, or a smaller quantization."
            )
        return 1
    if args.vision:
        print(
            "Includes vision. Replace ./photo.jpg with your image. Image tokens use the text context."
        )
    print(f"{'GiB':>7} {'Spare':>7}  {'Quant':<14}  Repository")
    for r in rows:
        print(
            f"{r['total_bytes'] / GIB:7.2f} {r['spare_bytes'] / GIB:7.2f}  {r['quant']:<14}  {r['repo']}"
        )
        if args.device == "mac":
            print(
                f"                 b{r['llama_build']} · Metal {r['metal_bytes'] // 2**20} MiB"
                f" + host {r['host_bytes'] // 2**20} MiB"
                f" + 2 MiB for rounding · single-output chat {r['chat_bytes'] / GIB:.2f} GiB"
            )
        if args.mtp:
            print("                 " + describe_mtp(r))
        if args.vision:
            p = r["projector"]
            print(
                f"                 + {p['repo']}/{p['path']} · {r['vision_delta_bytes'] / 2**20:.1f} MiB extra"
            )
            if r["image_may_fill_context"]:
                print(
                    "                   A large image can fill this context. Try a lower cap."
                )
    if args.check:
        row = rows[0]
        print(
            f"\n{row['status'].capitalize()} · {row['file_bytes'] / GIB:.2f} GiB on disk"
        )
        print(
            f"Weights {row['model_bytes'] / GIB:.2f} GiB · "
            f"context {row['context_bytes'] / GIB:.2f} GiB · "
            f"compute {row['compute_bytes'] / GIB:.2f} GiB"
            + (
                f" · encoder {row['projector_bytes'] / GIB:.2f} GiB"
                if args.vision
                else ""
            )
        )
        print(
            " · ".join(
                f"{cache} {n / GIB:.2f} GiB"
                for cache, n in row["total_bytes_by_cache"].items()
            )
        )
        longest = row["longest_fit_tokens"]
        print(
            f"Longest sampled fit with {args.kv} is {longest // 1024}K."
            if longest
            else f"No sampled context fits with {args.kv}."
        )
        if row["command"]:
            print(row["command"])
        print(row["url"])
    else:
        print(f"\nFirst match\n{rows[0]['command']}\n{rows[0]['url']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
