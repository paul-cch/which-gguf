"""Verify Loyal's pinned patch, apply it and add model credit to CLI and API output."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess as sp
import urllib.request
from pathlib import Path

BASE = "0e66caddc718cfabf35b7c04c4097a8cfa26eb4e"
REVISION = "1942c4667ec1ac4ba2c64513739f3b99390ab983"
REPO = "LoyalAI/Loyal-Puli-1.5-30B-GGUF"
PATCH = "llama.cpp-puli-tq1g.patch"
CHECKS = {
    PATCH: (78685, "8768645b4a25667ac82f68e6b48031b299b0d65d005cde20ad3adad21164d265"),
    "README.md": (
        4803,
        "3c1a539b350ddd34bc4097117312b5746fe7d3b4ed767aa484c2f7b0861d1ccb",
    ),
    "LICENSE-NAL.txt": (
        13405,
        "a9ea0204df7b1a1c83b3bdef4019e388167688846f3dfa71f941ef53f0da8db3",
    ),
    "LICENSE": (
        11358,
        "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
    ),
    "USAGE_POLICY.md": (
        5238,
        "d04f6dc1bba1bdef906c089b0e1b773dbdcc2189165f8ee776ba8f54081056af",
    ),
}
CREDIT = "Powered by Loyal Puli 1.5 by Loyal (https://loyal.ai)"


def verified(name: str, data: bytes):
    if (len(data), hashlib.sha256(data).hexdigest()) != CHECKS[name]:
        raise ValueError(f"Unexpected content in {name}")
    return data


def apply(source: Path, inputs: Path, local: Path | None):
    def git(*args):
        return sp.check_output(["git", "-C", str(source), *args], text=True).strip()

    if git("rev-parse", "HEAD") != BASE or git("status", "--porcelain"):
        raise ValueError("Use a clean checkout of llama.cpp b13449")
    inputs.mkdir()
    for name in CHECKS:
        if local:
            content = (local / name).read_bytes()
        else:
            url = f"https://huggingface.co/{REPO}/raw/{REVISION}/{name}"
            with urllib.request.urlopen(url, timeout=45) as reply:
                content = reply.read(CHECKS[name][0] + 1)
        with (inputs / name).open("xb") as file:
            file.write(verified(name, content))
    patch = str((inputs / PATCH).resolve())
    git("apply", "--check", patch)
    git("apply", patch)
    changed = git("diff", "--name-only", "HEAD").splitlines()
    if len(changed) != 26 or not all(
        p.startswith(("ggml/", "gguf-py/", "include/", "src/", "tests/"))
        for p in changed
    ):
        raise ValueError("Check patch contents")

    def change(name, old, new):
        p = source / name
        text = p.read_text(encoding="utf-8")
        if text.count(old) != 1:
            raise ValueError(f"Check {name}")
        p.write_text(
            "// Which GGUF? Added model attribution for the dedicated Puli 1.5 build.\n"
            + text.replace(old, new),
            encoding="utf-8",
        )

    before = 'srv->set_default_headers({{"Server", "llama.cpp"}});'
    after = (
        'srv->set_default_headers({{"Server", "llama.cpp"}, {"X-Model-Credit", "'
        + CREDIT
        + '"}});'
    )
    change("tools/server/server-http.cpp", before, after)
    for tool in ("cli", "server", "fit-params", "llama-bench"):
        name = f"tools/{tool}/main.cpp"
        start = "int main(int argc, char ** argv) {"
        change(
            name,
            start,
            "#include <cstdio>\n"
            + start
            + f'\n    std::fprintf(stderr, "{CREDIT}\\n");',
        )
    hashes = {
        p: hashlib.sha256((source / p).read_bytes()).hexdigest()
        for p in git("diff", "--name-only", "HEAD").splitlines()
    }
    if len(hashes) != 31:
        raise ValueError("Unexpected patch footprint")
    with (inputs.parent / "patched.json").open("x") as f:
        json.dump(
            {"source": BASE, "patch": CHECKS[PATCH][1], "modified": hashes},
            f,
            indent=2,
            sort_keys=True,
        )
        f.write("\n")
    print(CREDIT)
    print("Verified 26 changes from Loyal and added credit in five files.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument(
        "--local",
        type=Path,
        help="Existing directory with the original patch, card and licenses",
    )
    arg = parser.parse_args()
    apply(arg.source, arg.inputs, arg.local)
