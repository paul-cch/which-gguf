"""Look up GGUF files, Ollama IDs and tags using only the bundled snapshot."""

import argparse
import base64
import collections
import functools
import gzip
import hashlib
import json
import os
import re
import shlex
import stat
import sys
import zipfile
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

MXFP8_SHARD = "bf9480107e99f7ed867aa116468d6339433b62d9f39d222b05f18d73d6321d97"
MXFP8_WARNING = (
    "Stock llama.cpp cannot read the MXFP8 table in part 8 of DeepSeek V4.1 Flash "
    "1214 UD-Q8_K_XL correctly. Keep Q8_0 if you have it, or use --ple with a "
    "Q8_0 or BF16 table. See https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/"
    "blob/d84dcdef7b153330554f89c54070152486b12b8f/engram/README.md#mxfp8-note"
)

SPLIT = re.compile(r"(.*)-([0-9]{5})-of-([0-9]{5})(\.gguf)", re.IGNORECASE | re.DOTALL)
SHA = re.compile(r"(?:sha256[:-])?([0-9a-f]{12,64})", re.IGNORECASE)


def load_index():
    archive = Path(__file__).parent
    if archive.is_file():
        with zipfile.ZipFile(archive) as app:
            raw = app.read("digests.json.gz")
            summary = json.loads(app.read("identity-summary.json"))
    else:
        root = Path(__file__).resolve().parents[2]
        js = (root / "docs/identify/catalog.js").read_text(encoding="ascii")
        raw = base64.b64decode(js.split('"')[1], validate=True)
        summary = json.loads((root / "data/identity-summary.json").read_bytes())
    if hashlib.sha256(raw).hexdigest() != summary["catalog_sha256"]:
        raise ValueError("The bundled index does not match its recorded checksum")
    return json.loads(gzip.decompress(raw))


def digest(path):
    if not stat.S_ISREG(path.stat().st_mode):
        raise ValueError("Choose a regular file")
    sha = hashlib.sha256()
    size = 0
    with path.open("rb") as f:
        start = os.fstat(f.fileno())
        magic = f.read(4)
        sha.update(magic)
        size += len(magic)
        while True:
            chunk = f.read(4 << 20)
            if not chunk:
                break
            sha.update(chunk)
            size += len(chunk)
        end = os.fstat(f.fileno())
    if not size:
        raise ValueError("File is empty")
    if (
        size != start.st_size
        or size != end.st_size
        or start.st_mtime_ns != end.st_mtime_ns
    ):
        raise ValueError("File changed during the check")
    return sha.hexdigest(), size, magic == b"GGUF"


def origin(ref, name):
    repo, rev = ref
    return {
        "repo_id": repo,
        "revision": rev,
        "path": name,
        "url": "https://huggingface.co/" + repo + "/blob/" + rev + "/" + quote(name),
    }


class Catalog:
    def __init__(self, data):
        if data.get("version") != 1:
            raise ValueError("Unsupported index format")
        self.utc = data["utc"]
        self.refs = data["refs"]
        self.files = dict(data["digests"])
        self.layers = collections.defaultdict(list)
        self.manifests = {}
        self.tags = {}
        for tag, identifier, layers in data["ollama"]:
            self.tags[tag] = identifier
            record = self.manifests.setdefault(
                identifier, {"tags": [], "layers": layers}
            )
            if record["layers"] != layers:
                raise ValueError("Inconsistent Ollama manifest")
            record["tags"].append(tag)
            for role, sha, size in layers:
                if self.files.setdefault(sha, [size, []])[0] != size:
                    raise ValueError("Inconsistent file lengths")
                self.layers[sha].append(
                    {"role": role, "tag": tag, "manifest_sha256": identifier}
                )

    def file(self, sha, size=None):
        expected, paths = self.files.get(sha, (size, []))
        if size is not None and size != expected:
            raise ValueError("Length differs from index for this checksum")
        return {
            "sha256": sha,
            "file_bytes": expected,
            "hugging_face": [origin(self.refs[ref], name) for ref, name in paths],
            "ollama": self.layers.get(sha, []),
            **({"warning": MXFP8_WARNING} if sha == MXFP8_SHARD else {}),
        }

    def manifest(self, identifier):
        record = self.manifests[identifier]
        return {
            "manifest_sha256": identifier,
            "tags": record["tags"],
            "layers": [
                {"role": role, **self.file(sha, size)}
                for role, sha, size in record["layers"]
            ],
        }

    def lookup(self, query):
        match = SHA.fullmatch(query.strip())
        if match:
            prefix = match[1].lower()
            return {
                "kind": "prefix" if len(prefix) < 64 else "digest",
                "files": [self.file(h) for h in self.files if h.startswith(prefix)],
                "manifests": [
                    self.manifest(m) for m in self.manifests if m.startswith(prefix)
                ],
            }
        tag = query.strip()
        if not re.fullmatch(
            r"[a-z0-9][a-z0-9_.-]*:[\w.-]+", tag, re.ASCII
        ) or tag.startswith("sha256:"):
            raise ValueError(
                "Use a full digest, 12–64 hexadecimal digits or an Ollama tag"
            )
        item = self.tags.get(tag)
        return {
            "kind": "tag",
            "files": [],
            "manifests": [self.manifest(item)] if item else [],
        }

    @functools.cached_property
    def numbered(self):
        groups = collections.defaultdict(list)
        for sha, (_, paths) in self.files.items():
            for ref, name in paths:
                part = SPLIT.fullmatch(name)
                if part and 1 <= int(part[2]) <= int(part[3]):
                    key = ref, part[1], int(part[3]), part[4]
                    groups[key].append((int(part[2]), sha, name))
        return {key: sorted(parts) for key, parts in groups.items()}

    def split_sets(self, checked):
        result = []
        for (ref, prefix, total, _), parts in self.numbered.items():
            known = [i for i, sha, name in parts if sha in checked]
            if not known:
                continue
            repo, rev = self.refs[ref]
            listed = len(parts) == total and [i for i, _, _ in parts] == list(
                range(1, total + 1)
            )
            if len({i for i, _, _ in parts}) != len(parts):
                raise ValueError("Repeated part number")
            if len({sha for _, sha, _ in parts}) != len(parts):
                raise ValueError("Repeated part contents")
            result.append(
                {
                    "repo_id": repo,
                    "revision": rev,
                    "prefix": prefix,
                    "total": total,
                    "matched": sorted(known),
                    "complete": len(known) == total,
                    "unlisted": total - len(parts),
                    "first_url": origin(self.refs[ref], parts[0][2])["url"]
                    if listed
                    else None,
                    "reuse_bytes": sum(
                        self.files[sha][0] for _, sha, _ in parts if sha in checked
                    ),
                    "missing_bytes": sum(
                        self.files[sha][0] for _, sha, _ in parts if sha not in checked
                    )
                    if listed
                    else None,
                    "warning": MXFP8_WARNING
                    if any(sha == MXFP8_SHARD for _, sha, _ in parts)
                    else None,
                    "missing": [
                        origin(self.refs[ref], n)
                        for i, sha, n in parts
                        if sha not in checked
                    ],
                }
            )
        return sorted(result, key=lambda group: -len(group["matched"]) / group["total"])

    def alternatives(self, source):
        """Find target sets from published checksums alone, without opening files."""
        repo, revision, parts = target_files(self, source)
        first = origin([repo, revision], parts[0]["path"])["url"]
        digests = {item["sha256"] for item in parts}
        targets = [
            group
            for group in self.split_sets(digests)
            if group["total"] > 1 and group["first_url"] and group["first_url"] != first
        ]
        targets.sort(
            key=lambda g: (g["missing_bytes"], -g["reuse_bytes"], g["first_url"])
        )
        return {"kind": "alternatives", "source": first, "targets": targets}

    def scan(self, paths, expected):
        checked, files = set(), []
        for path in paths:
            sha, size, magic = digest(path)
            known = self.file(sha, size)
            files.append(
                {
                    "name": path.name,
                    "gguf_signature": magic,
                    "indexed": sha in self.files,
                    "expected_matches": sha == expected if expected else None,
                    "duplicate": sha in checked,
                    **known,
                }
            )
            checked.add(sha)
        return {"kind": "local", "files": files, "split_sets": self.split_sets(checked)}


def target_files(index, target):
    """Accept an exact public file page in this snapshot. No URL is fetched."""
    url = urlsplit(target)
    if (url.scheme, url.netloc, url.query, url.fragment) != (
        "https",
        "huggingface.co",
        "",
        "",
    ):
        raise ValueError("Use the pinned first-part URL from the comparison")
    fields = unquote(url.path, errors="strict").split("/", 5)
    if len(fields) != 6 or fields[0] or fields[3] != "blob":
        raise ValueError("Expected a pinned Hugging Face file page")
    repo, rev, filename = fields[1] + "/" + fields[2], fields[4], fields[5]
    match = SPLIT.fullmatch(filename)
    if not match or int(match[2]) != 1 or int(match[3]) < 2:
        raise ValueError("Choose the first numbered part")
    count = int(match[3])
    if not all(
        re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_ .()+@-]*", part)
        and not part.endswith((".", " "))
        for part in filename.split("/")
    ):
        raise ValueError("Use the manual instructions for this filename")
    ref = index.refs.index([repo, rev])
    parts = {}
    for sha, (size, paths) in index.files.items():
        for r, path in paths:
            if r != ref:
                continue
            other = SPLIT.fullmatch(path)
            if other and (other[1], other[3], other[4]) == (
                match[1],
                match[3],
                match[4],
            ):
                i = int(other[2])
                if i in parts or not 1 <= i <= count:
                    raise ValueError("Inconsistent part numbers")
                parts[i] = {"path": path, "sha256": sha, "file_bytes": size}
    if len(parts) != count or len({v["sha256"] for v in parts.values()}) != count:
        raise ValueError("Only complete sets with distinct parts are supported")
    return repo, rev, [parts[i] for i in range(1, count + 1)]


def prepare(index, target, paths, dest=None):
    """Check possible matches in full before creating any optional links."""
    repo, rev, parts = target_files(index, target)
    if dest is not None:
        if os.name != "posix":
            raise ValueError("Creating symbolic links is supported on Linux and macOS")
        if dest.exists() or dest.is_symlink() or not dest.parent.is_dir():
            raise ValueError("Choose a new folder under an existing directory")
    possible = {p["file_bytes"] for p in parts}
    found = {}
    for path in paths:
        path = path.resolve(strict=True)
        info = path.stat()
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("Choose regular files only")
        if info.st_size not in possible:
            continue
        sha, size, _ = digest(path)
        found.setdefault((sha, size), path)
    matched, missing = [], []
    for p in parts:
        source = found.get((p["sha256"], p["file_bytes"]))
        if source is not None:
            matched.append({**p, "source": str(source)})
        else:
            missing.append(p)
    report = {
        "kind": "reuse",
        "repo_id": repo,
        "revision": rev,
        "matched": matched,
        "missing": missing,
        "reuse_bytes": sum(p["file_bytes"] for p in matched),
        "missing_bytes": sum(p["file_bytes"] for p in missing),
        "linked": False,
    }
    if any(p["sha256"] == MXFP8_SHARD for p in parts):
        report["warning"] = MXFP8_WARNING
    if dest is not None and matched:
        # Only a new directory is allowed. No existing model or download is edited.
        dest.mkdir(mode=0o700)
        for part in matched:
            link = dest / part["path"]
            link.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            link.symlink_to(part["source"])
        report["linked"] = True
        report["directory"] = str(dest)
        if missing:
            report["command"] = shlex.join(
                [
                    "hf",
                    "download",
                    repo,
                    *(p["path"] for p in missing),
                    "--revision",
                    rev,
                    "--local-dir",
                    str(dest.absolute()),
                ]
            )
    return report


def show_reuse(result):
    print(result["repo_id"] + "@" + result["revision"])
    if "warning" in result:
        print(result["warning"])
    print(
        f"{result['reuse_bytes']:,} bytes matched · {result['missing_bytes']:,} bytes still needed"
    )
    for p in result["matched"]:
        print("  Match", ascii(p["path"]), "from", ascii(p["source"]))
    for p in result["missing"]:
        print("  Missing", ascii(p["path"]))
    if result["linked"]:
        print("Created local symbolic links in", ascii(result["directory"]))
        print("Keep the originals in place. Edits through a link change the original.")
        if "command" in result:
            print("To download the remaining parts, run this command in a POSIX shell.")
            print(result["command"])
    else:
        print(
            "No files written. Use --link-into NEW_FOLDER with matching inputs to create symbolic links."
        )


def describe(row, indent=""):
    print(indent + row["sha256"] + "  " + f"{row['file_bytes']:,} bytes")
    if "warning" in row:
        print(indent + row["warning"])
    for item in row["hugging_face"]:
        print(indent + "  " + item["url"])
    for layer in row["ollama"]:
        print(indent + "  Ollama " + layer["role"] + " · " + layer["tag"])


def show(result):
    print("Index · " + result["snapshot_utc"])
    if result["kind"] != "local":
        print("Index lookup only. No local file was checked.")
    if result["kind"] == "alternatives":
        print("Current set · " + result["source"])
        print(f"{len(result['targets'])} other complete sets share at least one file.")
        for group in result["targets"]:
            print(
                f"{group['missing_bytes']:,} bytes needed · {group['reuse_bytes']:,} bytes in common"
            )
            print("  " + group["first_url"])
            if group["warning"]:
                print("  " + group["warning"])
        return
    if result["kind"] == "prefix":
        print(
            "Possible matches by prefix. Compare all 64 characters to verify a digest."
        )
    if not result["files"] and not result.get("manifests"):
        print("No match in this snapshot.")
    for m in result.get("manifests", []):
        print("Ollama · " + ", ".join(m["tags"]))
        print("Manifest · " + m["manifest_sha256"])
        for layer in m["layers"]:
            print("  " + layer["role"])
            describe(layer, "    ")
    for row in result["files"]:
        if "name" in row:
            print(
                ascii(row["name"]) + (" · duplicate bytes" if row["duplicate"] else "")
            )
            if not row["gguf_signature"]:
                print("  Missing GGUF signature")
            if row["expected_matches"] is not None:
                print(
                    "  Expected SHA-256 "
                    + ("matches" if row["expected_matches"] else "DIFFERS")
                )
            if not row["indexed"]:
                print("  No matching file in this snapshot")
        describe(row, "  ")
    for group in result.get("split_sets", []):
        count = len(group["matched"])
        print(
            f"{group['repo_id']}@{group['revision'][:12]} · {group['prefix']} · {count}/{group['total']} parts matched"
        )
        for part in group["missing"]:
            print("  Missing " + part["url"])
        if group["unlisted"]:
            print(f"  {group['unlisted']} parts absent from index")
        else:
            print(f"  {group['missing_bytes']:,} more bytes needed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "files", nargs="*", type=Path, help="Local weights or renamed blobs"
    )
    parser.add_argument(
        "--lookup", metavar="ID", help="Checksum, Ollama ID or exact name:tag"
    )
    parser.add_argument(
        "--expect", metavar="SHA256", help="Compare one file with a full checksum"
    )
    parser.add_argument(
        "--json", action="store_true", help="Write machine-readable results"
    )
    parser.add_argument(
        "--target",
        metavar="FIRST_PART_URL",
        help="Check reusable parts for a pinned destination set",
    )
    parser.add_argument(
        "--alternatives",
        metavar="FIRST_PART_URL",
        help="List other complete downloads with matching parts, smallest transfer first",
    )
    parser.add_argument(
        "--link-into",
        metavar="NEW_FOLDER",
        type=Path,
        help="With --target, link matched parts into a new directory (Linux/macOS)",
    )
    args = parser.parse_args()
    if args.link_into is not None and not args.target:
        parser.error("--link-into requires --target")
    if args.target is not None and (
        not args.files or args.lookup is not None or args.expect is not None
    ):
        parser.error(
            "--target requires local files and cannot be combined with --lookup or --expect"
        )
    if (
        sum((args.lookup is not None, args.alternatives is not None, bool(args.files)))
        != 1
    ):
        parser.error("Choose local files, --lookup or --alternatives")
    expected = None
    if args.expect is not None:
        match = SHA.fullmatch(args.expect.strip())
        if len(args.files) != 1 or not match or len(match[1]) != 64:
            parser.error("--expect requires one file and a complete SHA-256")
        expected = match[1].lower()
    try:
        index = Catalog(load_index())
        if args.alternatives is not None:
            result = index.alternatives(args.alternatives)
            ok = bool(result["targets"])
        elif args.target is not None:
            result = prepare(index, args.target, args.files, args.link_into)
            ok = bool(result["matched"])
        elif args.lookup is not None:
            result = index.lookup(args.lookup)
            ok = bool(result["files"] or result["manifests"])
        else:
            result = index.scan(args.files, expected)
            ok = all(
                f["expected_matches"] if expected else f["indexed"]
                for f in result["files"]
            )
        result["snapshot_utc"] = index.utc
        if args.json:
            print(json.dumps(result, ensure_ascii=True))
        elif args.target is not None:
            show_reuse(result)
        else:
            show(result)
        return 0 if ok else 1
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        parser.error(ascii(str(exc)))


if __name__ == "__main__":
    sys.exit(main())
