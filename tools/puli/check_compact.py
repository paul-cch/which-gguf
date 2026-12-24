"""Check compact Puli 1.0 or 1.5 against the original AVX2 layout at two layers."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from puli_cpu import CREDIT, PULI_15_CREDIT
from puli_cpu.files import check_files, check_host, select_release, snapshot
from puli_cpu.mapped import EMBED, PackedFile
from puli_cpu.model import PROJ, embed_rows, embed_tables, load_layer
from safetensors import safe_open


def compare(directory, release):
    # The first release also stores some signed 8-bit projections in layer 49.
    layers = [0, 49] if release == "1.0" else [0, 51]
    rng = np.random.default_rng(254)
    ids = [200000, 1, 2, 127, 128, 100025, 201998, 202047]
    source = PackedFile(directory / "embedding.st")
    tables = tuple(source.get_tensor(EMBED + "." + k) for k in ("q", "s", "d"))
    with safe_open(directory / "embedding.st", framework="np") as old:
        np.testing.assert_array_equal(embed_tables(*tables, ids), embed_rows(old, ids))

    compact = PackedFile(directory / "scales.st")
    total = 0
    sizes = {}
    with safe_open(directory / "scales.st", framework="np") as old:
        for i in layers:
            a = load_layer(directory, old, i)
            b = load_layer(directory, compact, i, compact=True)
            size = orig = 0
            for key in a:
                if key in PROJ:
                    columns = len(a[key].arrays()["d"])
                    x = rng.normal(size=(5, columns)).astype("f")
                    for precise in (False, True):
                        v1 = a[key].evaluate(x, 2, precise)
                        v2 = b[key].evaluate(x, 2, precise)
                        np.testing.assert_array_equal(v1, v2)
                        total += v1.size
                else:
                    np.testing.assert_array_equal(a[key], b[key])
                size += b[key].nbytes
                orig += a[key].nbytes
            if size >= orig:
                raise ValueError(f"No reduction in layer {i}")
            sizes[str(i)] = {"compact": size, "repacked": orig}
            del a, b
    return {
        "credit": CREDIT if release == "1.0" else PULI_15_CREDIT,
        "source": snapshot(release, False).revision,
        "layers": sizes,
        "same_floats": total,
        "embedding_rows": len(ids),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    check_host()
    release = select_release(args.directory)
    print(CREDIT if release == "1.0" else PULI_15_CREDIT, file=sys.stderr, flush=True)
    check_files(args.directory, release=release)
    print(json.dumps(compare(args.directory, release), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
