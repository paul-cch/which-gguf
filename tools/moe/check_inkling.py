"""Compare the Inkling sizing template with a pinned original GGUF header.

Example on Linux with the b13638 Vulkan build and the Mesa software ICD:
python3 tools/moe/check_inkling.py --fetch-header --reference
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import which_gguf_device as planner  # noqa: E402


def header(args, proof, repo):
    size = proof["header"]
    if not 32 < size < 16 * 1024**2:
        raise ValueError("Check header length")
    if args.file:
        with args.file.open("rb") as f:
            data = f.read(size)
    else:
        uri = f"https://huggingface.co/{repo}/resolve/{proof['revision']}/{proof['file']}"
        request = Request(uri, headers={"Range": f"bytes=0-{size-1}", "Accept-Encoding": "identity"})
        with urlopen(request, timeout=45) as res:
            if res.status != 206 or res.headers.get("Content-Range") != f"bytes 0-{size-1}/{proof['size']}":
                raise ValueError("Server did not honor the header range")
            data = res.read(size + 1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != proof["header_sha256"]:
        raise ValueError("Header does not match the pinned revision")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--file", type=Path, help="Local GGUF or saved original header")
    source.add_argument("--fetch-header", action="store_true", help="Request only the pinned header")
    parser.add_argument("--device", default="Vulkan0", help="Single llama.cpp device")
    parser.add_argument("--binary", default=planner.BINARY)
    parser.add_argument("--reference", action="store_true", help="Also require exact b13638 software Vulkan rows")
    args = parser.parse_args()
    binary = shutil.which(args.binary)
    if not binary:
        parser.error(planner.USAGE)
    proof = json.loads((ROOT / "data/inkling-moe-check.json").read_text())
    example = json.loads((ROOT / "data/inkling-moe.json").read_text())
    item, data = planner.select(planner.bundle(True), example["repo"], example["quant"])
    part, = item["parts"]
    if (item["revision"] != proof["revision"] or part["sha256"] != proof["sha256"]
            or part["path"] != proof["file"] or part["bytes"] != proof["size"]
            or part["payload_bytes"] + proof["header"] != part["bytes"]):
        raise ValueError("Check pinned template and header metadata")
    prefix = header(args, proof, example["repo"])
    args.context = example["context_tokens"]
    args.no_kv_offload = False
    with tempfile.TemporaryDirectory() as tmp:
        template = planner.prepare(Path(tmp), item, data)
        original = Path(tmp) / "original-header.gguf"
        planner.sparse(original, prefix, part["payload_bytes"])
        for case in proof["runs"]:
            args.kv = case["kv"]
            mib = case["mib"]
            expected = planner.probe(binary, original, args, "all", mib)["rows"]
            observed = planner.probe(binary, template, args, "all", mib)["rows"]
            if expected != observed:
                raise ValueError(f"Different memory breakdowns for {args.kv} at {mib} MiB")
            fields = [r[k] for r in observed for k in ("model", "context", "compute")]
            totals = [r["self"] for r in observed]
            if args.reference and (fields != case["cli"] or totals != case["totals"]
                                   or [r["kind"] for r in observed] != ["device", "host"]):
                raise ValueError("These plans differ from the saved software Vulkan run")
            print(args.kv, mib, "MiB cache request, matching plans in MiB", totals)


if __name__ == "__main__":
    main()
