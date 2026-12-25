"""Compare the CPU decoders before GGUF quantization. No downloads."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from weights import (
    ATTRIBUTION,
    DECODER,
    PINS,
    decode_vocab,
    open_source,
    require,
    vocab_chunks,
)


def compare(got, expected, tolerance, label):
    require(got.shape == expected.shape and got.size > 0, label)
    peak = float(np.max(np.abs(expected)))
    err = float(np.max(np.abs(got - expected))) / (peak or 1)
    require(np.isfinite(err) and err <= tolerance, f"{label} relative to peak: {err}")
    return err


def check_tables(ref, w, name):
    """Call the vendor codec on larger pieces than the dense converter."""
    c = ref.vendor()
    vb = ref.codebook(w, "vocab_lut_i8")
    reference = torch.tensor(vb)
    cursor, maximum = 0, 0
    pieces = iter(vocab_chunks(ref, w, name))
    for pos, buf, meta in vocab_chunks(ref, w, name, 2048):
        require(pos == cursor, "token order")
        other = c._dequant_vocab_packed(
            buf, meta, name, reference, torch.device("cpu"), torch.float32
        ).numpy()
        while cursor < pos + meta["NV"]:
            offset, raw, desc = next(pieces)
            require(
                offset == cursor and cursor + desc["NV"] <= pos + meta["NV"], "rows"
            )
            actual = decode_vocab(ref, name, vb, raw, desc)
            rows = slice(cursor - pos, cursor - pos + desc["NV"])
            maximum = max(
                maximum, compare(actual, other[rows], 1e-5, f"{name} {cursor}")
            )
            cursor += desc["NV"]
    require(cursor == 200058 and next(pieces, None) is None, "table length")
    return {"rows": cursor, "peak_relative_error": maximum}


def check_experts(ref, w):
    c = ref.vendor()
    table = ref.codebook(w)
    examples = {}
    for layer in range(ref.N_LAYER):
        for side in ("gu", "dn"):
            scope = f"L{layer:02d}"
            rates = w.arr(scope, f"{side}::rates")
            for r in np.unique(rates):
                experts = np.flatnonzero(rates == r)
                examples.setdefault((side, int(r)), (layer, int(experts[-1])))
    result = []
    for (side, rate), (layer, expert) in sorted(examples.items()):
        scope = f"L{layer:02d}"
        raw = {
            n[4:]: w.arr(sc, n)
            for sc, n in w.entries
            if sc == scope and n.startswith(side + "::")
        }
        side_ref = c.CompactExpertSide.from_raw_dict(
            raw, layer, side, torch.device("cpu")
        )
        ref_rot = side_ref.materialize_rotated(
            torch.tensor(table), torch.tensor([expert])
        )[0].float()
        del side_ref, raw
        rotated = ref.decode_expert(w, layer, side, expert, table, rotated=True)
        a = compare(rotated, ref_rot.numpy(), 4e-3, f"{side} rate {rate} rotated")
        del rotated
        actual = ref.decode_expert(w, layer, side, expert, table)
        b = compare(
            actual,
            c.rot_apply(ref_rot, layer, side, inv=True).numpy(),
            4e-3,
            f"{side} rate {rate}",
        )
        result.append(
            {
                "side": side,
                "rate": rate,
                "layer": layer,
                "expert": expert,
                "rotated_relative_error": a,
                "peak_relative_error": b,
            }
        )
        del actual, ref_rot
    return result


def check_attention(ref, w):
    c = ref.vendor()
    result = {}
    for layer in (0, 5, 6, 17, 23):
        for name in ref.ATTN:
            scope = f"L{layer}.{name}"
            raw = {n: w.arr(sc, n) for sc, n in w.entries if sc == scope}
            other = c._dequant_attn_linear(
                raw, layer, name, torch.device("cpu"), torch.float32
            )
            actual = ref.decode_attn(w, layer, name)
            result[scope] = compare(actual, other.numpy(), 1e-5, scope)
            del actual, other
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("decoder", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    require(not args.report.exists(), "choose a new report")
    print(ATTRIBUTION, flush=True)
    ref, w = open_source(args.original, args.decoder)
    torch.set_num_threads(1)
    result = {
        "credit": ATTRIBUTION,
        "source": PINS["revision"],
        "decoder_sha256": DECODER,
        "before_quantization": True,
        "torch": torch.__version__,
        "numpy": np.__version__,
    }
    for side in ("embed", "head"):
        result[side] = check_tables(ref, w, side)
        print(side, result[side], flush=True)
    result["experts"] = check_experts(ref, w)
    print("expert rates checked", len(result["experts"]), flush=True)
    result["attention"] = check_attention(ref, w)
    print("attention matrices checked", len(result["attention"]), flush=True)
    with args.report.open("x") as f:
        json.dump(result, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
