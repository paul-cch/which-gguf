"""Read bounded public GGUF prefixes and rebuild sizing templates for the device planner."""

from __future__ import annotations

import hashlib
import http.client
import json
import math
import os
import re
import struct
import time
from contextlib import contextmanager
from urllib.parse import urljoin, urlsplit

from which_gguf import hub_link

MIB = 1024**2
HUB = "https://huggingface.co"
PUBLIC = "Choose a public, ungated model with an exact GGUF file link or OWNER/REPO:QUANT."
BAD = "This is not a supported GGUF text model. Check the revision, parts and file type."
DIRECT = "Select the main GGUF text model. Projectors, separate tables and draft files need their own tools."
PART = re.compile(r"(.+)-(\d{5})-of-(\d{5})(\.gguf)", re.IGNORECASE | re.ASCII)
SIDECAR = re.compile(
    r"mmproj|projector|vocoder|imatrix|(?:^|[/_.-])draft(?:[/_.-]|$)|"
    r"(?:^|/)(?:mtp|dflash2?|dspark|eagle3|ngram|ple)(?:[/_.-]|$)",
    re.IGNORECASE,
)
LABEL = re.compile(
    r"(?:^|[_.-])((?:(?:UD|QAD|INT4)-)?(?:[IT]?Q\d_[A-Z0-9_]+|B?FP?16|F32|(?:MX|NV)FP4(?:_MOE)?))"
    r"(?:-split)?\.gguf$",
    re.IGNORECASE | re.ASCII,
)
CDN = re.compile(
    r"(?:[a-z0-9-]+\.)*cdn\.hf\.co|cas-bridge\.xethub\.hf\.co|cdn-lfs(?:-[a-z0-9-]+)?\.(?:hf\.co|huggingface\.co)"
)
HEX = re.compile("[a-f0-9]{64}")


def require(ok, message=BAD):
    if not ok:
        raise ValueError(message)


def parse_target(text):
    if "://" not in text:
        require(":" in text, PUBLIC)
        text = HUB + "/" + text
    link = hub_link(text)
    require(link, PUBLIC)
    repo, rev, path, label = link
    require(bool(path) != bool(label) and len(repo) <= 193 and len(rev) <= 96, PUBLIC)
    require(
        re.fullmatch("main|[0-9a-f]{40}", rev),
        "Use main or the full 40-character commit.",
    )
    if path:
        require(not SIDECAR.search(path), DIRECT)
    return repo, rev, path, label


def group(file):
    match = PART.fullmatch(file)
    if not match:
        require(
            not re.search(r"-\d+-of-\d+\.gguf$", file, re.IGNORECASE),
            "Choose a standard numbered GGUF split.",
        )
        return [file]
    stem, index, length, suffix = match.groups()
    count = int(length)
    require(1 <= int(index) <= count <= 32, "Use a complete GGUF with at most 32 parts.")
    return [f"{stem}-{i:05d}-of-{length}{suffix}" for i in range(1, count + 1)]


def quant(file):
    split = PART.fullmatch(file)
    base = split[1] + split[4] if split else file
    match = LABEL.search(base.rsplit("/", 1)[-1])
    return match[1].upper() if match else None


def choose(info, target):
    repo, rev, path, label = target
    require(
        isinstance(info, dict)
        and isinstance(info.get("id"), str)
        and info["id"].isascii()
        and info["id"].lower() == repo.lower()
        and info.get("gated") is False
        and info.get("private") is False
        and isinstance(info.get("siblings"), list)
        and isinstance(info.get("sha"), str)
        and re.fullmatch("[a-f0-9]{40}", info["sha"]),
        PUBLIC,
    )
    require(rev == "main" or info["sha"] == rev, "The Hub returned a different commit.")
    files = {}
    for entry in info["siblings"]:
        require(isinstance(entry, dict) and isinstance(entry.get("rfilename"), str), PUBLIC)
        file = entry["rfilename"]
        if not (
            file.lower().endswith(".gguf")
            and len(file) <= 1024
            and all(re.fullmatch("[A-Za-z0-9_][A-Za-z0-9._-]*", part) for part in file.split("/"))
        ):
            continue
        if SIDECAR.search(file):
            continue
        require(file not in files, PUBLIC)
        files[file] = entry
    if label:
        choices = {
            file
            for file in files
            if quant(file) == label.upper()
            and (not PART.fullmatch(file) or PART.fullmatch(file)[2] == "00001")
        }
        require(
            len(choices) == 1,
            "The quantization did not select exactly one build. Paste a GGUF file URL.",
        )
        (path,) = choices
    names = group(path)
    require(
        all(n in files for n in names),
        "A file or numbered part is missing at this revision.",
    )
    parts = []
    for name in names:
        source = files[name]
        size = source.get("size")
        lfs = source.get("lfs")
        require(
            type(size) is int
            and 4096 <= size < 2**40
            and isinstance(lfs, dict)
            and lfs.get("size") == size
            and isinstance(lfs.get("sha256"), str)
            and HEX.fullmatch(lfs["sha256"]),
            "Check the file size and SHA-256 entry on the Hub.",
        )
        parts.append({"path": name, "bytes": size, "hub_sha256": lfs["sha256"]})
    require(sum(p["bytes"] for p in parts) <= 2**40, "Choose a model no larger than 1 TiB.")
    return {
        "repo": info["id"],
        "revision": info["sha"],
        "quant": quant(names[0]),
        "parts": parts,
    }


@contextmanager
def response(url, *, size=None, limit=None, start=0):
    """No Hub tokens, cookies, .netrc, proxies or automatic redirect body reads."""
    headers = {"Accept-Encoding": "identity", "User-Agent": "which-gguf-device/1.9"}
    if size is not None:
        require(type(limit) is int and 0 <= start < limit <= size and limit - start < size)
        headers["Range"] = f"bytes={start}-{limit - 1}"
    for hop in range(5):
        endpoint = urlsplit(url)
        host = endpoint.netloc.lower()
        require(
            endpoint.scheme == "https"
            and (host == "huggingface.co" or (hop and size is not None and CDN.fullmatch(host))),
            "Unexpected Hub redirect.",
        )
        client = http.client.HTTPSConnection(host, timeout=30)
        result = None
        try:
            client.request(
                "GET",
                endpoint.path + ("?" + endpoint.query if endpoint.query else ""),
                headers=headers,
            )
            result = client.getresponse()
            if result.status in (301, 302, 303, 307, 308):
                location = result.getheader("Location")
                require(location and len(location) <= 16384, "Missing Hub redirect.")
                url = urljoin(url, location)
                continue
            require(
                result.getheader("Content-Encoding", "identity").lower() == "identity",
                "Expected uncompressed GGUF data.",
            )
            length = result.getheader("Content-Length")
            if size is None:
                require(
                    result.status == 200
                    and (length is None or (length.isdecimal() and int(length) <= 4 * MIB)),
                    PUBLIC,
                )
            else:
                require(
                    result.status == 206
                    and result.getheader("Content-Range") == f"bytes {start}-{limit - 1}/{size}"
                    and length == str(limit - start)
                    and not result.getheader("Transfer-Encoding"),
                    "The server did not confirm the requested byte range. Stopped before reading the body.",
                )
            yield result
            return
        finally:
            if result is not None:
                result.close()
            client.close()
    raise ValueError("Too many redirects from the Hub.")


# GGUF v2/v3 scalar widths. The block layouts come from gguf-py at llama.cpp b13638.
SCALARS = {
    0: "B",
    1: "b",
    2: "H",
    3: "h",
    4: "I",
    5: "i",
    6: "f",
    7: "?",
    10: "Q",
    11: "q",
    12: "d",
}
LAYOUTS = {
    0: (1, 4),
    1: (1, 2),
    2: (32, 18),
    3: (32, 20),
    6: (32, 22),
    7: (32, 24),
    8: (32, 34),
    9: (32, 36),
    10: (256, 84),
    11: (256, 110),
    12: (256, 144),
    13: (256, 176),
    14: (256, 210),
    15: (256, 292),
    16: (256, 66),
    17: (256, 74),
    18: (256, 98),
    19: (256, 50),
    20: (32, 18),
    21: (256, 110),
    22: (256, 82),
    23: (256, 136),
    24: (1, 1),
    25: (1, 2),
    26: (1, 4),
    27: (1, 8),
    28: (1, 8),
    29: (256, 56),
    30: (1, 2),
    34: (256, 54),
    35: (256, 66),
    39: (32, 17),
    40: (64, 36),
    41: (128, 18),
    42: (64, 18),
    43: (1, 1),
    143: (128, 28),
}


class Prefix:
    """Keep the original header only until its offsets and digest are known."""

    def __init__(self, stream, limit, deadline, lead=b""):
        self.stream, self.limit, self.deadline = stream, limit, deadline
        self.data = bytearray(lead)
        self.pos = 0

    def advance(self, n):
        start = self.pos
        end = start + n
        require(
            end <= self.limit,
            "The GGUF header exceeds the prefix limit or is incomplete.",
        )
        while end > len(self.data):
            require(time.monotonic() < self.deadline, "Timed out reading GGUF metadata.")
            chunk = self.stream.read(min(65536, self.limit - len(self.data)))
            require(chunk, "The server stopped before the end of the GGUF header.")
            self.data.extend(chunk)
        self.pos = end
        return start

    def number(self, fmt):
        return struct.unpack_from("<" + fmt, self.data, self.advance(struct.calcsize("<" + fmt)))[0]

    def word(self):
        n = self.number("Q")
        require(0 < n <= 256)
        i = self.advance(n)
        value = self.data[i : i + n]
        require(re.fullmatch(rb"[A-Za-z0-9_.-]+", value))
        return value.decode("ascii")

    def field(self):
        kind = self.number("I")
        if kind in SCALARS:
            return kind, self.number(SCALARS[kind])
        if kind == 8:
            size = self.number("Q")
            start = self.advance(size)
            return kind, bytes(self.data[start : self.pos]) if size <= 128 else None
        require(kind == 9)
        element, count = self.number("I"), self.number("Q")
        require(count <= 2_000_000)
        if element == 8:
            for _ in range(count):
                self.advance(self.number("Q"))
        else:
            require(element in SCALARS)
            self.advance(count * struct.calcsize("<" + SCALARS[element]))
        return kind, (element, count)


def padded(n, alignment):
    return (n + alignment - 1) // alignment * alignment


def string(value):
    raw = value.encode("ascii")
    return struct.pack("<Q", len(raw)) + raw


def field(name, fmt, value):
    return string(name) + struct.pack("<I", fmt) + value


def text(name, value):
    return field(name, 8, string(value))


def metadata(p, count):
    # Keep offsets into the bounded prefix. Never expand arrays of tokenizer strings.
    fields = {}
    for _ in range(count):
        start = p.pos
        key = p.word()
        require(key not in fields)
        kind, value = p.field()
        fields[key] = (kind, value, start, p.pos)
    return fields


def scalar(fields, key, kind=4, default=None):
    if key not in fields:
        require(default is not None)
        return default
    actual, value, *_ = fields[key]
    require(actual == kind and value is not None)
    return value


def sizing_fields(p, fields, arch):
    # Same policy as tools/shape.cpp. Remove free text, special tokens, templates,
    # vocabulary and merges. Only numeric sizing fields and named enums survive.
    kept = []
    vocab = 0
    if "tokenizer.ggml.tokens" in fields:
        kind, vocab = scalar(fields, "tokenizer.ggml.tokens", 9)
        require(kind == 8 and 0 < vocab <= 1_000_000)
    for name, (kind, value, start, end) in fields.items():
        if name in {
            "split.no",
            "split.count",
            "split.tensors.count",
            "general.architecture",
            "general.alignment",
            "general.file_type",
            "general.quantization_version",
        }:
            require(kind in {2, 4, 5} or (name == "general.architecture" and kind == 8))
        elif arch and name.startswith(arch + "."):
            if name == "deepseek41.engram.token_map":
                require(kind == 9 and value[0] == 5)
                kept.append(field(name, 9, struct.pack("<IQ", 5, value[1]) + bytes(value[1] * 4)))
                continue
            if kind == 8:
                require(
                    name in {arch + ".rope.scaling.type", "nemochonk.router_bias_space"}
                    and value
                    and re.fullmatch(rb"[A-Za-z0-9_.-]+", value),
                    "This model uses an unsupported architecture setting.",
                )
            elif kind == 9:
                require(value[0] != 8 and value[1] <= 4096)
            elif kind in (6, 12):
                require(math.isfinite(value))
        else:
            continue
        kept.append(p.data[start:end])
    if not arch:
        return kept
    kept.append(text("general.name", "Sizing template only (no weights)"))
    if arch == "apertus":
        for key in ("xielu.alpha_n", "xielu.alpha_p", "xielu.beta", "xielu.eps"):
            kept.append(field(key, 6, struct.pack("<f", 1.0)))
    if vocab and arch in ("inkling2", "inkling2_loop"):
        # Embeddings include padding. This architecture also needs the unpadded count.
        words = bytearray(struct.pack("<IQ", 8, vocab))
        for i in range(vocab):
            words.extend(string(f"t{i}"))
        kept.extend(
            (
                text("tokenizer.ggml.model", "llama"),
                field("tokenizer.ggml.tokens", 9, words),
            )
        )
    else:
        kept.append(text("tokenizer.ggml.model", "no_vocab"))
    if arch + ".vocab_size" not in fields and arch + ".block_count" in fields:
        require(vocab)
        kept.append(field(arch + ".vocab_size", 4, struct.pack("<I", vocab)))
    return kept


def dimensions(p, fields):
    architecture = scalar(fields, "general.architecture", 8)
    require(
        re.fullmatch(rb"[a-z0-9_-]+", architecture)
        and scalar(fields, "general.type", 8, b"model") == b"model",
        DIRECT,
    )
    arch = architecture.decode("ascii")
    layers = scalar(fields, arch + ".block_count")
    draft = scalar(fields, arch + ".nextn_predict_layers", default=0)
    context = scalar(fields, arch + ".context_length")
    require(0 <= draft < layers <= 512 and 512 <= context <= 2**27, DIRECT)
    require(0 < scalar(fields, arch + ".embedding_length") <= 131072)
    require(0 < scalar(fields, arch + ".vocab_size", default=1) <= 1_000_000)
    for suffix in (".expert_count", ".expert_used_count"):
        name = arch + suffix
        if name in fields and fields[name][0] == 9:
            kind, count = scalar(fields, name, 9)
            require(kind in (4, 5) and 0 < count <= layers)
            end = fields[name][3]
            values = struct.unpack_from(f"<{count}{SCALARS[kind]}", p.data, end - count * 4)
            require(all(0 <= n <= 4096 for n in values))
        else:
            require(scalar(fields, name, default=0) <= 4096)
    if arch == "inkling2_loop":
        start = scalar(fields, arch + ".loop.start")
        end = scalar(fields, arch + ".loop.end")
        passes = scalar(fields, arch + ".loop.count")
        require(0 < start < end <= layers and 1 <= passes <= 512 and draft == 0)
        layers += (passes - 1) * (end - start)
        require(layers <= 512)
    return {"architecture": arch, "layers": layers - draft, "limit": context}


def read_part(stream, budget, deadline, build, index, seen, lead=b""):
    p = Prefix(stream, budget, deadline, lead)
    size = build["parts"][index]["bytes"]
    count = len(build["parts"])
    require(p.number("I") == 0x46554747 and p.number("I") in (2, 3))
    tensors, keys = p.number("Q"), p.number("Q")
    require(tensors <= 65536 - len(seen) and 0 < keys <= 4096)
    require(tensors or (count > 1 and index == 0))
    fields = metadata(p, keys)
    alignment = scalar(fields, "general.alignment", default=32)
    require(1 <= alignment <= 4096 and alignment & (alignment - 1) == 0)
    if count > 1 or any(k.startswith("split.") for k in fields):
        declared = scalar(fields, "split.count", 2)
        require(
            scalar(fields, "split.no", 2) == index
            and (declared == count or declared == 0 and count == 1),
            "GGUF split metadata does not match the file names.",
        )
        total = scalar(fields, "split.tensors.count", 5)
        require(
            tensors <= total <= 65536 and build.setdefault("tensors", total) == total,
            "The parts declare different tensor counts.",
        )
    if index == 0:
        build.update(dimensions(p, fields))
        arch = build["architecture"]
        if build["architecture"] == "qwen4exp" and "qwen4exp.ple.layers" in fields:
            build["needs_ple"] = True
    else:
        # Some Inkling builds repeat the architecture on each numbered part.
        arch = scalar(fields, "general.architecture", 8, b"")
        require(
            not arch or arch == build["architecture"].encode("ascii"),
            "The parts declare different model architectures.",
        )
        require(
            all(
                k.startswith(("split.", "general.")) or k == "tokenizer.ggml.model" for k in fields
            ),
            "This split repeats model metadata outside part one.",
        )
        arch = arch.decode("ascii")
    directory = bytearray()
    data_end = 0
    for _ in range(tensors):
        name = p.word()
        require(name not in seen and len(name) < 64)
        seen.add(name)
        rank = p.number("I")
        require(1 <= rank <= 4)
        shape = [p.number("Q") for _ in range(rank)]
        fmt, offset = p.number("I"), p.number("Q")
        require(fmt in LAYOUTS and all(0 < n <= 2**31 - 1 for n in shape))
        block, width = LAYOUTS[fmt]
        require(shape[0] % block == 0 and offset == padded(data_end, alignment))
        # gguf_write_to_file in b13638 serializes four dimensions per tensor.
        directory.extend(string(name))
        directory.extend(struct.pack("<I4QIQ", 4, *shape, *([1] * (4 - rank)), fmt, offset))
        data_end = offset + math.prod(shape) // block * width
        require(data_end <= size)
    if not tensors:
        require(size in (p.pos, padded(p.pos, alignment)))
        p.advance(size - p.pos)
    else:
        p.advance(padded(p.pos, alignment) - p.pos)
    require(
        data_end <= size - p.pos <= padded(data_end, alignment),
        "The tensor sizes do not match the published file size.",
    )
    kept = sizing_fields(p, fields, arch)
    header = struct.pack("<4sIQQ", b"GGUF", 3, tensors, len(kept)) + b"".join(kept) + directory
    template = header.ljust(padded(len(header), alignment), b"\0")
    require(len(template) <= 16 * MIB)
    build["parts"][index].update(
        header_bytes=p.pos,
        header_sha256=hashlib.sha256(memoryview(p.data)[: p.pos]).hexdigest(),
        payload_bytes=size - p.pos,
        template=hashlib.sha256(template).hexdigest(),
        prefix_bytes=len(p.data),
        range_limit=budget,
    )
    return template


def load(target):
    """Pin one public build. Fetch no redirects supplied by the user or GGUF metadata."""
    require(
        os.getenv("HF_HUB_OFFLINE", "").upper() not in ("1", "TRUE", "ON", "YES"),
        "The live file check needs network access. HF_HUB_OFFLINE is enabled.",
    )
    query = parse_target(target)
    repo, rev, _, _ = query
    deadline = time.monotonic() + 180
    try:
        with response(f"{HUB}/api/models/{repo}/revision/{rev}?blobs=true") as result:
            body = result.read(4 * MIB + 1)
            require(len(body) <= 4 * MIB, PUBLIC)
            build = choose(json.loads(body), query)
        data, seen = {}, set()
        for i, part in enumerate(build["parts"]):
            url = f"{HUB}/{build['repo']}/resolve/{build['revision']}/{part['path']}"
            limit = min((1 if i else 32) * MIB, part["bytes"] // 2)
            require(time.monotonic() < deadline, "Timed out reading GGUF metadata.")
            lead = b""
            if i == 0 and len(build["parts"]) > 1 and part["bytes"] <= 32 * MIB:
                # A split can put only metadata in its first part. Read its fixed
                # header before requesting the rest. Never request a whole weight file.
                with response(url, size=part["bytes"], limit=24) as first:
                    lead = first.read(24)
                require(len(lead) == 24 and lead[:4] == b"GGUF")
                if struct.unpack_from("<Q", lead, 8)[0] == 0:
                    limit = part["bytes"]
            with response(url, size=part["bytes"], limit=limit, start=len(lead)) as stream:
                template = read_part(stream, limit, deadline, build, i, seen, lead)
            data[part["template"]] = template
    except (
        OSError,
        http.client.HTTPException,
        UnicodeError,
        json.JSONDecodeError,
        RecursionError,
    ):
        raise ValueError(
            "Could not read the public GGUF. Check the link, network and Hub availability."
        ) from None
    require(
        len(seen) == build.setdefault("tensors", len(seen)),
        "The parts have missing tensors.",
    )
    require(
        "token_embd.weight" in seen and any(k.startswith("blk.0.") for k in seen),
        DIRECT,
    )
    require(
        not build.pop("needs_ple", False) or "per_layer_token_embd.weight" in seen,
        "This Qwen4 model needs a separate n-gram table. Choose a self-contained build.",
    )
    return build, data
