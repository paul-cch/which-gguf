"""Exercise two of Loyal's original Triton kernels with known synthetic inputs.

This optional test runs the pinned packed_ops.py, which you supply and review.
It never reads model weights. Use Python 3.11+ in a trusted environment.
"""

import argparse
import hashlib
import importlib.util
import os
import sys
import tempfile
from pathlib import Path

EXPECTED = {
    "a64a90795bef1dd932663480d842c92406d66ab226644ee8c5928f9ab1541218": "Loyal Puli 30B",
    "b834d02a9ad225075d71b7d392cf2e922c8fba3cae60581cea8dee3331128192": "Loyal Puli 1.5",
}


def cases(torch, ops, device, dtype):
    # Pick just the first and last column of each synthetic matrix. With 512
    # columns, the ternary row boundaries fall inside a group of five trits.
    n, k = 3, 512
    x = torch.zeros((2, k), device=device, dtype=dtype)
    x[0, 0] = 1
    x[1, -1] = 2
    for quad in (False, True):
        if quad:
            q = torch.full((n, k // 2), 0x98, dtype=torch.uint8, device=device)
            scale = torch.full((n, k // 64), 2, dtype=torch.float16, device=device)
            gain = ref = None
            expected = [[1.0] * n, [6.0] * n]
        else:
            codes = torch.arange(n * k, device=device) % 3
            codes = torch.nn.functional.pad(codes, (0, -codes.numel() % 5))
            powers = torch.tensor([1, 3, 9, 27, 81], device=device)
            q = (codes.reshape(-1, 5) * powers).sum(1).to(torch.uint8)
            scale = torch.full((n, k // 128), 128, dtype=torch.uint8, device=device)
            gain = torch.full(
                (n, k // 64), 0b11100100, dtype=torch.uint8, device=device
            )
            ref = torch.tensor(
                [[1.0], [2.0], [3.0]], device=device, dtype=torch.float16
            )
            expected = [[-0.62, 1.24, 0.0], [0.0, -5.92, 8.88]]
        target = torch.tensor(expected, device=device, dtype=torch.float32)
        for size in (1, 2):
            result = ops.linear(x[:size], q, scale, gain, ref)
            want = target[:size].to(dtype)
            # Triton 3.9's CPU interpreter can truncate a BF16 store. Check the
            # two exact representations separately and require nearest on CUDA.
            if (
                device == "cpu"
                and dtype == torch.bfloat16
                and not torch.equal(result, want)
            ):
                want = (
                    (target[:size].view(torch.int32) >> 16).to(torch.int16).view(dtype)
                )
                print("Interpreter used BF16 truncation for this store.")
            torch.testing.assert_close(result, want, atol=0, rtol=0)
            label = "4-bit" if quad else "ternary"
            print(f"{device} {dtype} {label}, {size} input row(s) passed")


def compile_only(ops):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    for fn in (ops._mv, ops._expand):
        for k, quad in ((6656, True), (6656, False), (4096, False), (19968, False)):
            storage = "*fp16" if quad else "*u8"
            pointers = {
                "Q": "*u8",
                "Scale": storage,
                "Gain": storage,
                "Ref": "*fp16",
                "Y": "*bf16",
            }
            if fn is ops._mv:
                pointers = {"X": "*bf16", **pointers}
            values = {"K": k, "QUAD": quad, "A": 512}
            source = ASTSource(
                fn=fn,
                signature={**pointers, **dict.fromkeys(values, "constexpr")},
                constexprs=values,
                attrs={(i,): [["tt.divisibility", 16]] for i in range(len(pointers))},
            )
            for arch in (80, 86, 89, 120):
                code = triton.compile(
                    source, target=GPUTarget("cuda", arch, 32), options={"num_warps": 4}
                )
                binary = code.asm["cubin"]
                if binary[:4] != b"\x7fELF" or f"sm_{arch}" not in code.asm["ptx"]:
                    raise RuntimeError("Unexpected compilation target")
                kind = "4-bit" if quad else "ternary"
                print(
                    f"{fn.__name__} {kind} K={k} sm_{arch} compiled, {len(binary)} bytes"
                )
    print("Compiled 32 variants offline. No CUDA execution.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "packed_ops", type=Path, help="Local copy of Loyal's packed_ops.py"
    )
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--gpu",
        action="store_true",
        help="Run the original kernels on tiny CUDA inputs",
    )
    mode.add_argument(
        "--interpret",
        action="store_true",
        help="Run FP32 and BF16 cases in the CPU interpreter",
    )
    mode.add_argument(
        "--compile", action="store_true", help="Build kernels offline with Triton 3.9"
    )
    args = cli.parse_args()
    with args.packed_ops.open("rb") as stream:
        source = stream.read(65537)
    model = EXPECTED.get(hashlib.sha256(source).hexdigest())
    if not model:
        cli.error("Unexpected packed_ops.py. Use a pinned Puli 1.0 or 1.5 revision.")
    os.environ["TRITON_INTERPRET"] = "1" if args.interpret else "0"
    print(f"Powered by {model} by Loyal (https://loyal.ai)")
    # Import the bytes we checked, keeping any neighbouring modules and stale
    # bytecode in the user's model folder out of the Python import path.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "packed_ops.py"
        path.write_bytes(source)
        spec = importlib.util.spec_from_file_location("puli_packed_ops", path)
        ops = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = ops
        spec.loader.exec_module(ops)
        import torch

        if args.compile:
            compile_only(ops)
        elif args.interpret:
            cases(torch, ops, "cpu", torch.float32)
            cases(torch, ops, "cpu", torch.bfloat16)
        else:
            if not torch.version.cuda or not torch.cuda.is_available():
                cli.error("No CUDA GPU is visible to PyTorch.")
            cases(torch, ops, "cuda", torch.bfloat16)


if __name__ == "__main__":
    main()
