"""Rebuild the CPU-only entries from the project's published allocation reports."""

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "docs/quick/loyal.js"
FORMATS = ("f16", "q8_0", "q4_0")


def load(path):
    return json.loads((ROOT / path).read_bytes())


def rows(name):
    with (ROOT / "data" / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def build():
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    inventory = load("tools/quick/files.json")
    catalog = {}
    profiles = []

    def add(repo, name, base, slug, label, files, credit, values, steps, lazy=0):
        meta = inventory[repo]
        assert all(f in meta["files"] for f in files)
        source = catalog.setdefault(repo, dict(repo=repo, revision=meta["revision"], name=name,
                                               base_model=base, credit=credit, guide=slug, variants=[]))
        assert source["credit"] == credit and source["guide"] == slug
        expected = {key: {2**n for n in range(11, 11 + steps)} for key in FORMATS}
        profile = {key: {} for key in FORMATS}
        models = set()
        for row in values:
            key = row.get("kv_type", row.get("key_type"))
            ctx = int(row["context_tokens"])
            if ctx > max(expected[key]):
                # Puli 1.5 has three extra 256K rows. Use the advertised 128K.
                assert slug == "puli15" and ctx == 262144
                continue
            assert key in profile and ctx not in profile[key]
            model, state, work, total = [int(row[k + "_bytes"]) for k in ("model", "context", "compute", "total")]
            assert model + state + work == total and min(model, state, work) > 0
            models.add(model)
            profile[key][ctx] = [state, work]
        assert {k: set(v) for k, v in profile.items()} == expected
        model, = models
        source["variants"].append(dict(quant=label, files=files, model_bytes=model, profile=len(profiles),
                                       lazy_bytes=lazy, context_limit=max(expected["f16"])))
        profiles.append(profile)

    loyal = load("docs/loyal-6gb/memory.json")
    add("paulccg/Loyal-6GB-TQ1_0-GGUF", "Loyal 6GB", "LoyalAI/loyal-6gb", "loyal", "TQ1_0",
        [dict(path="Loyal-6GB-TQ1_0.gguf", bytes=loyal["output_bytes"], sha256=loyal["output_sha256"])],
        "Loyal 6GB by Loyal. Converted by Which GGUF?", rows("loyal-6gb-memory.csv"), 8)
    for key, entry in load("tools/puli/split/models.json").items():
        first = key == "which-10"
        name = "Loyal Puli 30B" if first else "Loyal Puli 1.5 30B"
        slug = "puli10" if first else "puli15"
        base = "LoyalAI/Loyal-Puli-" + ("" if first else "1.5-") + "30B"
        source = {"which-10": "puli-memory.csv", "which-15": "puli-1.5-memory.csv"}.get(
            key, "puli-1.5-loyal-memory.csv")
        filtered = [r for r in rows(source) if "quant" not in r or r["quant"] == entry["quant"]]
        files = [{k: entry[k] for k in ("bytes", "path", "sha256")}]
        add(entry["repo"], name, base, slug, entry["quant"], files, entry["credit"], filtered, 7)
    pups = load("data/pack-of-pups.json")
    for key, entry in pups["models"].items():
        values = [r for r in rows("pack-of-pups-server.csv")
                  if r["variant"] == key and r["key_type"] == r["value_type"]]
        add(entry["repo"], "Pack of Pups", pups["base"]["repo"], key, entry["quant"], entry["files"],
            "Pack of Pups by Loyal. One server slot.", values, 8, pups["lazy_bytes"])
    for packed in (True, False):
        folder = "neutrino-2/" + ("packed/" if packed else "")
        meta = load("data/" + folder + "conversion.json")
        repo = "paulccg/Neutrino-2-" + ("Trellis" if packed else "GGUF")
        files = [dict(path=meta["name"], bytes=meta["size"], sha256=meta["sha256"])]
        values = []
        for row in rows(folder + "cpu-fit.csv"):
            if row["key"] != row["value"]:
                continue
            # The CLI truncates the total and its components independently.
            # Keep a 1 MiB allowance above its total, as in the paired guide.
            model, state, work, total = [int(row[k + "_MiB"]) for k in ("model", "context", "compute", "self")]
            assert 0 <= total - (model + state + work) <= 2 and work > 0
            values.append(dict(
                kv_type=row["key"], context_tokens=row["tokens"],
                model_bytes=model << 20, context_bytes=state << 20,
                compute_bytes=(total + 1 - model - state) << 20,
                total_bytes=(total + 1) << 20,
            ))
        build = "Trellis" if packed else "Q5_0"
        add(repo, "Neutrino-2", "FermionResearch/Neutrino-2", "trellis" if packed else "neutrino",
            build, files, meta["credit"], values, 7)
    assert set(inventory) == set(catalog) and len(profiles) == 11
    for repo, source in catalog.items():
        assert sorted((f for v in source["variants"] for f in v["files"]), key=lambda f: f["path"]) == sorted(
            inventory[repo]["files"], key=lambda f: f["path"])
    return dict(schema=1, sources=list(catalog.values()), profiles=profiles)


def render():
    raw = json.dumps(build(), ensure_ascii=True, separators=(",", ":"), sort_keys=True)
    return ("/* Generated by tools/quick/loyal.py. */\nconst QuickCPU = " + raw +
            ";\nif (typeof module !== 'undefined') module.exports = QuickCPU;\n")


if __name__ == "__main__":
    OUT.write_text(render(), encoding="utf-8", newline="\n")
