"""Read public Ollama tag pages and registry manifests without fetching blobs."""

from __future__ import annotations

import argparse
import datetime
import fcntl
import hashlib
import json
import os
import re
import time
from html.parser import HTMLParser
from pathlib import Path

import requests
from snapshot import check, now, save

MEDIA = "application/vnd.docker.distribution.manifest.v2+json"
REGISTRY = "https://registry.ollama.ai/v2/library/"
LIBRARY = "https://ollama.com/library"
NAME = r"[a-z0-9][a-z0-9_.-]{0,80}"
TAG = r"(?:latest|[0-9]+(?:\.[0-9]+)?[bm](?:-(?:q4_K_M|q8_0|fp16))?)"
ROLES = {
    "application/vnd.ollama.image." + v: v for v in ("model", "projector", "draft")
}


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        href = dict(attrs).get("href")
        if (
            tag == "a"
            and href
            and href.startswith("/library/")
            and href not in self.links
        ):
            self.links.append(href)


def response(s, url, accept):
    with s.get(
        url,
        timeout=(12, 35),
        headers={"Accept": accept},
        allow_redirects=False,
        stream=True,
    ) as r:
        if r.status_code != 200:
            raise requests.HTTPError(str(r.status_code), response=r)
        content = bytearray()
        for block in r.iter_content(64 * 1024):
            check(len(content) + len(block) < 8 * 1024**2, "Oversize response")
            content.extend(block)
        return bytes(content)


def links(s, root, family=None):
    if family:
        check(re.fullmatch(NAME, family), "Invalid library name")
    path = root / ((family + "-tags.json") if family else "library.json")
    if not path.exists():
        time.sleep(1.5)
        page = Links()
        page.feed(
            response(
                s, LIBRARY + ("/" + family + "/tags" if family else ""), "text/html"
            ).decode()
        )
        check(page.links, "Missing library page")
        save(path, page.links)
    return list(dict.fromkeys(json.loads(path.read_bytes())))


def selection(s, root):
    names = [a[9:] for a in links(s, root) if re.fullmatch("/library/" + NAME, a)]
    check(len(names) >= 40, "Incomplete library list")
    families = {}
    for family in names[:40]:
        prefix = "/library/" + family + ":"
        tags = [
            a[len(prefix) :]
            for a in links(s, root, family)
            if a.startswith(prefix) and re.fullmatch(TAG, a[len(prefix) :])
        ]
        families[family] = tags[:24]
        print(family, len(tags[:24]), "tags", flush=True)
    save(root / "ollama-sources.json", {"utc": now(), "families": families})


def extract(tag, raw):
    obj = json.loads(raw)
    if obj.get("schemaVersion") != 2 or obj.get("mediaType") != MEDIA:
        return None
    layers = []
    for item in obj.get("layers", []):
        role = ROLES.get(item.get("mediaType"))
        if role:
            val = item["digest"]
            check(
                re.fullmatch("sha256:[a-f0-9]{64}", val) and 24 <= item["size"] < 2**53,
                "Bad layer",
            )
            layers.append([role, val[7:], item["size"]])
    if not any(role == "model" for role, _, _ in layers):
        return None
    return {
        "tag": tag,
        "manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "layers": layers,
    }


def fetch(s, root):
    data = json.loads((root / "ollama-sources.json").read_bytes())
    folder = root / "manifests"
    folder.mkdir(exist_ok=True)
    records = []
    excluded = {}
    for name, tags in data["families"].items():
        check(re.fullmatch(NAME, name), "Unexpected model name")
        for tag in tags:
            check(re.fullmatch(TAG, tag), "Unexpected tag")
            label = name + ":" + tag
            dest = folder / (name + "@" + tag + ".json")
            if not dest.exists():
                time.sleep(1.5)
                try:
                    raw = response(s, REGISTRY + name + "/manifests/" + tag, MEDIA)
                    json.loads(raw)
                    with dest.open("xb") as f:
                        f.write(raw)
                except requests.HTTPError as ex:
                    if ex.response.status_code not in (401, 403, 404, 410):
                        raise
                    excluded[label] = "HTTP " + str(ex.response.status_code)
                    continue
            row = extract(label, dest.read_bytes())
            if row is None:
                excluded[label] = "No single public model layer"
            else:
                row["checked_utc"] = datetime.datetime.fromtimestamp(
                    dest.stat().st_mtime, datetime.UTC
                ).isoformat(timespec="seconds")
                records.append(row)
        print(name, len(records), "manifests,", len(excluded), "omitted", flush=True)
    save(
        root / "ollama-index.json",
        {"selection_utc": data["utc"], "manifests": records, "omitted": excluded},
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("action", choices=("select", "fetch"))
    args = cli.parse_args()
    os.umask(0o077)
    args.folder.mkdir(exist_ok=True, parents=True)
    with (args.folder / "ollama.lock").open("a") as f, requests.Session() as session:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        session.headers.update(
            {
                "User-Agent": "which-gguf-metadata/1.0 (+https://github.com/paul-cch/which-gguf)"
            }
        )
        if args.action == "select":
            check(
                not (args.folder / "ollama-sources.json").exists(),
                "Selection already saved",
            )
            selection(session, args.folder)
        else:
            check(
                not (args.folder / "ollama-index.json").exists(), "Index already saved"
            )
            fetch(session, args.folder)
