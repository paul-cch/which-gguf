"""Package the stand-alone Node server as an MCP bundle and write the registry manifest."""

import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"
MCP = ROOT / "mcp"


def main():
    manifest = json.loads((MCP / "manifest.json").read_text())
    version = manifest["version"]
    if version != json.loads((MCP / "package.json").read_text())["version"]:
        raise ValueError("Check the MCP manifest and server versions")
    target = DIST / "which-gguf.mcpb"
    files = {
        "manifest.json": MCP / "manifest.json",
        "icon.png": MCP / "icon.png",
        "server/index.js": DIST / "which-gguf-mcp.cjs",
        "LICENSE": ROOT / "LICENSE",
        "DATA-LICENSE.md": ROOT / "data/LICENSE.md",
    }
    with zipfile.ZipFile(target, "w") as archive:
        for name, file in files.items():
            entry = zipfile.ZipInfo(name)
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, file.read_bytes())
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    github = manifest["repository"]["url"].removesuffix(".git")
    record = {
        "$schema": "https://static.modelcontextprotocol.io/schemas/2025-12-11/server.schema.json",
        "name": "space.hf.static.paulccg-which-gguf/which-gguf",
        "title": manifest["display_name"],
        "description": manifest["description"],
        "repository": {"url": github, "source": "github"},
        "version": version,
        "websiteUrl": manifest["homepage"],
        "icons": [{
            "src": "https://paulccg-which-gguf.static.hf.space/icon.svg",
            "mimeType": "image/svg+xml", "sizes": ["any"],
        }],
        "packages": [{
            "registryType": "mcpb",
            "identifier": f"{github}/releases/download/v{version}/{target.name}",
            "fileSha256": digest,
            "transport": {"type": "stdio"},
        }],
    }
    (DIST / "server.json").write_text(json.dumps(record, indent=2) + "\n")
    print(target.name, target.stat().st_size, digest)


if __name__ == "__main__":
    main()
