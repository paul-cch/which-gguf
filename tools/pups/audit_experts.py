"""Recheck every saved expert slice and trace sampled rows back to compressed trits."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict

import numpy as np
from gguf import GGUFReader, dequantize
from layout import file
from pilot import dense
from safetensors import safe_open
from weights import (
    SOURCE,
    WORK,
    Matrix,
    Q,
    config,
    digest,
    encode,
    library,
    require,
    restore,
)


def trace(main, steps, spec, layer, part, index, row, lib):
    # Reconstruct a few source rows at a time from the safetensors slices.
    # A row boundary can fall in the middle of a packed byte. Include up to
    # four previous rows so this view starts at an integral byte.
    operation = "down" if part == "down" else "gate_up"
    key = f"model.language_model.layers.{layer}.mlp.experts.{operation}_proj"
    count, rows, width = spec["expert_shapes"][key]
    require(count == 256 and width in (2048, 512), key)
    source = index * rows + row + (rows // 2 if part == "up" else 0)
    low = source - source % 5
    a, b = low * width, (source + 1) * width
    codes = main.get_slice(key + ".trits")[a // 5 : (b + 4) // 5]
    scales = main.get_slice(key + ".scale")[low : source + 1].astype(np.float32)
    ratios = steps.get_slice(key + ".ratio")[a // 16 : b // 16]
    signs = np.array(spec["signs"][str(width)], dtype=np.float32)
    levels = np.array(spec["levels"], dtype=np.float32)
    args = tuple(
        np.ascontiguousarray(v).reshape(-1)
        for v in (codes, scales, ratios, signs, levels)
    )
    require(
        args[0].size == (b - a + 4) // 5
        and args[1].size * 256 == args[2].size * 16 == b - a
        and signs.size == width,
        "Bad source view",
    )
    ref = dense(args, source - low, 1)
    actual = restore(lib, args, source - low, 1)
    diff = float(abs(ref - actual).max())
    require(diff < 1e-5, "Expert recovery disagrees with dense Hadamard")
    return actual, diff


def check_tensor(lib, fit, spec, main, steps, shard, t, record):
    _, layer, kind, _ = t.name.split(".")
    layer = int(layer)
    part = kind.split("_")[1]
    require(part in ("gate", "up", "down") and 0 <= layer < 40, t.name)
    rows, width = (2048, 512) if part == "down" else (512, 2048)
    require(t.shape.tolist() == [width, rows, 256], "Wrong expert shape")
    require(t.tensor_type == (Q.IQ2_S if part == "down" else Q.IQ2_XS), "Wrong format")
    view = t.data[shard * 64 : (shard + 1) * 64]
    require(
        view.nbytes == record["bytes"]
        and hashlib.sha256(view).hexdigest() == record["sha256"],
        "Saved expert bytes changed",
    )
    fit_weights = fit.get(t.name, 256, width)
    worst = 0.0
    # Boundaries plus one interior expert and row, spread across the layers.
    for index in (0, 1 + (layer * 29 + shard * 17) % 62, 63):
        expert = index + 64 * shard
        picks = [0, 1 + (layer * 103 + expert * 31) % (rows - 2), rows - 1]
        recovered = []
        for row in picks:
            x, diff = trace(main, steps, spec, layer, part, index, row, lib)
            worst = max(worst, diff)
            recovered.append(x)
        code, back = encode(
            lib, np.concatenate(recovered), t.tensor_type, fit_weights[expert]
        )
        saved = np.asarray(t.data[expert, picks])
        require(np.array_equal(saved, code), "Unexpected expert row " + t.name)
        require(
            np.allclose(dequantize(saved, t.tensor_type), back, rtol=2e-6, atol=1e-7),
            "GGUF decoder mismatch",
        )
    return part, worst, 9 * width


def check(path, partial=False):
    data = json.loads((WORK / "experts.json").read_bytes())
    finished = data["finished"]
    lib, spec, fit = library(), config(), Matrix("unsloth")
    g = GGUFReader(str(path))
    require(
        len(g.tensors) == 120 and g.fields["split.no"].contents() == 1, "Wrong split"
    )
    worst = 0.0
    counts = values = 0
    totals = defaultdict(lambda: np.zeros(4, np.float64))
    for j in range(4):
        paths = [
            SOURCE / f"{stem}-{j + 1:05d}-of-00004.safetensors"
            for stem in ("experts", "expert-steps")
        ]
        with (
            safe_open(paths[0], framework="np") as main,
            safe_open(paths[1], framework="np") as steps,
        ):
            for t in g.tensors:
                key = f"{j}/{t.name}"
                if partial and key not in finished:
                    continue
                rec = finished.pop(key)
                part, delta, n = check_tensor(lib, fit, spec, main, steps, j, t, rec)
                totals[part] += np.asarray(rec["sums"], np.float64)
                worst = max(worst, delta)
                values += n
                counts += 1
                if partial and counts == 3:
                    return {"sample": counts, "values": values, "max_abs": worst}
    require(
        not partial
        and not finished
        and counts == 480
        and digest(path) == data["sha256"],
        "Incomplete expert audit",
    )
    errors = {}
    for part, metrics in totals.items():
        err, ref, werr, wref = map(float, metrics)
        require(all(math.isfinite(x) and x > 0 for x in metrics), "Invalid error")
        errors[part] = {
            "squared_error_ratio": err / ref,
            "weighted_squared_error_ratio": werr / wref,
        }
    return {
        "sha256": data["sha256"],
        "checked_slices": counts,
        "sampled_rows": counts * 9,
        "sampled_values": values,
        "max_dense_abs_difference": worst,
        "experts_per_slice_sample": 3,
        "error_by_projection": errors,
    }


if __name__ == "__main__":
    print(json.dumps(check(file(2)), indent=2, allow_nan=False))
