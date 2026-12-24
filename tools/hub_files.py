"""Check the published Hub file lists and print a manifest without making a network request."""

from __future__ import annotations

import argparse
import hashlib
import json
import posixpath
import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
LIST = ROOT / "hub/files.json"


def path_parts(name):
    parts = name.split("/")
    if not all(re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", part) for part in parts):
        raise ValueError(f"Unexpected manifest path {name!r}")
    return parts


def files(kind):
    pairs = json.loads(LIST.read_text(encoding="utf-8"))[kind]
    result = {}
    for dest, name in pairs.items():
        path_parts(dest)
        path = ROOT.joinpath(*path_parts(name))
        if path.resolve() != path or not path.is_file():
            raise ValueError(f"Check the source for {dest}: {name}")
        result[dest] = path
    return result


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls = []

    def handle_starttag(self, tag, attrs):
        self.urls.extend(
            value for key, value in attrs if key in ("href", "src") and value
        )


def check(kind, manifest):
    card = manifest["README.md"].read_text(encoding="utf-8")
    if kind == "dataset":
        paths = re.findall(r"^ +path: (\S+)$", card.split("---\n")[1], re.MULTILINE)
        if not paths or set(paths) - manifest.keys():
            raise ValueError(
                f"Check dataset paths: {sorted(set(paths) - manifest.keys())}"
            )
        # Datasets picks one loader for the repository. Keep CSV downloads out
        # of the viewer configuration even when their paths are valid.
        for name in paths:
            if not name.endswith(".parquet"):
                raise ValueError(f"Viewer tables must be Parquet: {name}")
            with manifest[name].open("rb") as stream:
                if stream.read(4) != b"PAR1" or stream.seek(0, 2) < 12:
                    raise ValueError(f"Invalid Parquet header: {name}")
                stream.seek(-4, 2)
                if stream.read(4) != b"PAR1":
                    raise ValueError(f"Invalid Parquet footer: {name}")
        return
    if "app_file: index.html" not in card or "index.html" not in manifest:
        raise ValueError("Check the entry page")
    for name, file in manifest.items():
        if file.suffix == ".html":
            links = Links()
            links.feed(file.read_text(encoding="utf-8"))
            urls = links.urls
        elif file.suffix == ".css":
            urls = re.findall(
                r"""url\(['"]?([^'")]+)""", file.read_text(encoding="utf-8")
            )
        else:
            continue
        for url in urls:
            target = urlsplit(url)
            if target.scheme or target.netloc or not target.path:
                continue
            path = unquote(target.path)
            if path.endswith("/"):
                path += "index.html"
            dest = posixpath.normpath(posixpath.join(posixpath.dirname(name), path))
            if dest.lstrip("/") not in manifest:
                raise ValueError(f"Missing Space file {dest} linked from {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("space", "dataset"))
    parser.add_argument(
        "--paths", action="store_true", help="Print source paths instead of hashes"
    )
    args = parser.parse_args()
    mapping = files(args.kind)
    check(args.kind, mapping)
    result = {
        name: path.relative_to(ROOT).as_posix()
        if args.paths
        else hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in mapping.items()
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
