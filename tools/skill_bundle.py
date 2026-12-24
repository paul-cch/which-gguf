"""Build a self-contained offline copy of the skill with its CLI and data."""

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / "skills/which-gguf"


def main():
    files = {
        "SKILL.md": SKILL / "SKILL.md",
        "agents/openai.yaml": SKILL / "agents/openai.yaml",
        "scripts/which_gguf.py": ROOT / "which_gguf.py",
        "scripts/which_gguf_moe.py": ROOT / "which_gguf_moe.py",
        "scripts/docs/moe/plans.json.gz": ROOT / "docs/moe/plans.json.gz",
        "scripts/which_gguf_context.py": ROOT / "which_gguf_context.py",
        "scripts/docs/context-length/plans.json": ROOT / "docs/context-length/plans.json",
        "scripts/docs/apple-metal.json.gz": ROOT / "docs/apple-metal.json.gz",
        "scripts/docs/catalog.json": ROOT / "docs/catalog.json",
        "scripts/docs/vision.json": ROOT / "docs/vision.json",
        "scripts/docs/mtp/plans.json": ROOT / "docs/mtp/plans.json",
        "LICENSE": ROOT / "LICENSE",
        "scripts/docs/LICENSE.md": ROOT / "data/LICENSE.md",
    }
    out = ROOT / "dist/which-gguf-skill.zip"
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w") as archive:
        for path, source in files.items():
            entry = zipfile.ZipInfo("which-gguf/" + path)
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, source.read_bytes())
    print(out.name, out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
