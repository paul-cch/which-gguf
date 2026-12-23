"""Index public GGUF checksums from Hugging Face model metadata only."""

from __future__ import annotations

import argparse
import datetime
import fcntl
import json
import os
import re
import time
import unicodedata
from pathlib import Path
from urllib.parse import quote

import requests

HUB = "https://huggingface.co/api/models"
DEFAULT = Path(__file__).resolve().parents[2] / "docs/catalog.json"
METADATA_LIMIT = 12 * 1024**2


def check(ok, text):
    if not ok:
        raise ValueError(text)


def pair(repo, sha):
    check(
        re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*/[a-zA-Z0-9_][a-zA-Z0-9_.-]*", repo),
        "Invalid model ID",
    )
    check(re.fullmatch(r"[a-f0-9]{40}", sha), "Invalid revision")
    return repo, sha


def now():
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


def save(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def fetch(session, path, params):
    with session.get(
        HUB + path, params=params, timeout=(12, 45), stream=True, allow_redirects=False
    ) as r:
        if r.status_code != 200:
            raise requests.HTTPError(str(r.status_code), response=r)
        content = bytearray()
        for block in r.iter_content(64 * 1024):
            check(
                len(content) + len(block) <= METADATA_LIMIT, "Large metadata response"
            )
            content.extend(block)
        return json.loads(content)


def public(row):
    return all(row.get(k) is False for k in ("private", "gated", "disabled"))


def select(session, catalog):
    cohort = {}
    for sort, count in (("downloads", 1000), ("trendingScore", 250)):
        result = fetch(
            session,
            "",
            {
                "filter": "gguf",
                "direction": -1,
                "sort": sort,
                "limit": count,
                "gated": "false",
                "expand[]": ["sha", "private", "gated", "disabled", sort],
            },
        )
        check(len(result) == count, "Incomplete ranked page")
        check(
            [r[sort] for r in result]
            == sorted((r[sort] for r in result), reverse=True),
            "Results out of order",
        )
        for i, r in enumerate(result, 1):
            if public(r):
                key = pair(r["id"], r["sha"])
                cohort.setdefault(key, {})[sort] = i
    for s in json.loads(catalog.read_bytes())["sources"]:
        cohort.setdefault(pair(s["repo"], s["revision"]), {})["picker"] = True
    return {
        "utc": now(),
        "sources": [
            {"repo": repo, "revision": sha, **tags}
            for (repo, sha), tags in cohort.items()
        ],
    }


def safe(path):
    return (
        isinstance(path, str)
        and 0 < len(path) <= 1024
        and path.lower().endswith(".gguf")
        and "\\" not in path
        and all(part not in ("", ".", "..") for part in path.split("/"))
        and not any(unicodedata.category(c).startswith("C") for c in path)
    )


def read_metadata(session, source):
    repo, rev = pair(source["repo"], source["revision"])
    data = fetch(session, "/" + quote(repo) + "/revision/" + rev, {"blobs": "true"})
    check(data["id"].lower() == repo.lower() and data["sha"] == rev, "Moved source")
    if not public(data):
        return {"excluded": "restricted"}
    records = {}
    skipped = 0
    for f in data["siblings"]:
        name = f["rfilename"]
        if not name.lower().endswith(".gguf"):
            continue
        lfs = f.get("lfs") or {}
        size = f.get("size")
        sha = lfs.get("sha256", "")
        if not (
            safe(name)
            and isinstance(size, int)
            and 24 <= size < 2**53
            and size == lfs.get("size")
            and re.fullmatch(r"[a-f0-9]{64}", sha)
        ):
            skipped += 1
            continue
        check(name not in records, "Duplicate filename")
        records[name] = [size, sha]
    return {"files": records, "skipped": skipped}


def download(session, folder, count):
    sources = json.loads((folder / "selection.json").read_bytes())["sources"]
    cache = folder / "metadata"
    cache.mkdir(exist_ok=True)
    total = 0
    fresh = 0
    for i, source in enumerate(sources):
        path = cache / f"{i:04d}.json"
        if path.exists():
            record = json.loads(path.read_bytes())
            check(record["source"] == source, "Source list changed")
        else:
            if count and fresh >= count:
                break
            if fresh:
                time.sleep(1.25)  # Keep well below the anonymous API allowance.
            try:
                info = read_metadata(session, source)
            except requests.HTTPError as ex:
                if ex.response.status_code not in (401, 403, 404, 410):
                    raise
                info = {"excluded": str(ex.response.status_code)}
            record = {"source": source, "utc": now(), **info}
            save(path, record)
            fresh += 1
        total += len(record.get("files", {}))
        if (i + 1) % 50 == 0 or i + 1 == len(sources):
            print(
                i + 1,
                "of",
                len(sources),
                "revisions,",
                total,
                "file records",
                flush=True,
            )
    print("New source records", fresh, "GGUF entries so far", total)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("action", choices=("select", "fetch"))
    parser.add_argument("--catalog", type=Path, default=DEFAULT)
    parser.add_argument("--max-new", type=int)
    args = parser.parse_args()
    os.umask(0o077)
    args.folder.mkdir(exist_ok=True, parents=True)
    with (args.folder / "index.lock").open("a") as guard, requests.Session() as session:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        session.headers.update(
            {
                "User-Agent": "which-gguf-metadata/1.0 (+https://github.com/paul-cch/which-gguf)"
            }
        )
        if args.action == "select":
            target = args.folder / "selection.json"
            check(not target.exists(), "Selection already saved")
            item = select(session, args.catalog)
            save(target, item)
            print(item["utc"], len(item["sources"]), "repo revisions")
        else:
            download(session, args.folder, args.max_new)


if __name__ == "__main__":
    main()
