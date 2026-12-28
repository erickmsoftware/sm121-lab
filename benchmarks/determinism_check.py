#!/usr/bin/env python3
"""Bit-exact (0-ULP) and batch-invariance verification utilities for GPU kernels."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
from collections.abc import Callable
from typing import Any


def _float_to_ordered_int(val: float, bits: int = 32) -> int:
    if bits == 32:
        u = struct.unpack("<I", struct.pack("<f", val))[0]
        return u ^ 0xFFFFFFFF if (u & 0x80000000) else u ^ 0x80000000
    if bits == 64:
        u = struct.unpack("<Q", struct.pack("<d", val))[0]
        return u ^ 0xFFFFFFFFFFFFFFFF if (u & 0x8000000000000000) else u ^ 0x8000000000000000
    raise ValueError(f"Unsupported float width: {bits}")


def compare_sequences_ulp(
    actual: list[float], expected: list[float], bits: int = 32
) -> dict[str, Any]:
    """Compare two equal-length float sequences with exact ULP distance & NaN/Inf checks."""
    if len(actual) != len(expected):
        raise ValueError(f"Length mismatch: {len(actual)} vs {len(expected)}")
    max_ulp = 0
    max_abs = 0.0
    mismatches = 0
    nonfinite_mismatches = 0
    for a, b in zip(actual, expected, strict=True):
        a_nan, b_nan = math.isnan(a), math.isnan(b)
        if a_nan or b_nan:
            if not (a_nan and b_nan):
                nonfinite_mismatches += 1
                mismatches += 1
            continue
        if math.isinf(a) or math.isinf(b):
            if a != b:
                nonfinite_mismatches += 1
                mismatches += 1
            continue
        ua = _float_to_ordered_int(a, bits=bits)
        ub = _float_to_ordered_int(b, bits=bits)
        # Treat -0.0 and +0.0 as equal only at abs diff; ULP distinguishes sign bits.
        ulp = abs(ua - ub)
        if ulp > 0:
            mismatches += 1
            max_ulp = max(max_ulp, ulp)
            max_abs = max(max_abs, abs(a - b))
    return {
        "count": len(actual),
        "mismatches": mismatches,
        "nonfinite_mismatches": nonfinite_mismatches,
        "max_ulp": max_ulp,
        "max_abs_diff": max_abs,
        "bit_exact": mismatches == 0,
    }


def tensor_sha256(tensor: Any) -> str:
    """Return a deterministic SHA-256 hex digest of a PyTorch tensor's raw bytes."""
    import torch

    cpu = tensor.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(cpu).hexdigest()


def verify_batch_invariance(
    fn: Callable[[Any], Any],
    single_input: Any,
    batch_sizes: tuple[int, ...] = (1, 4, 16),
) -> dict[str, Any]:
    """Check whether batching identical rows changes row-0 raw output bits."""
    import torch

    digests: dict[int, str] = {}
    ref_row: Any = None
    for bs in batch_sizes:
        batched = single_input.expand(bs, *single_input.shape[1:]).contiguous()
        with torch.no_grad():
            out = fn(batched)
        row0 = out[0:1].contiguous()
        digests[bs] = tensor_sha256(row0)
        if ref_row is None:
            ref_row = row0
    base = digests[batch_sizes[0]]
    return {
        "batch_sizes": list(batch_sizes),
        "digests": digests,
        "batch_invariant": all(d == base for d in digests.values()),
    }


def run_gpu_self_test() -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required for --self-test")

    torch.manual_seed(0)
    a = torch.randn((1, 256), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16)

    def op(x: torch.Tensor) -> torch.Tensor:
        return torch.mm(x, w)

    # Same-shape repeat determinism check
    r1 = op(a)
    r2 = op(a)
    repeat_exact = tensor_sha256(r1) == tensor_sha256(r2)
    ulp = compare_sequences_ulp(
        r1.float().cpu().flatten().tolist(), r2.float().cpu().flatten().tolist()
    )
    inv = verify_batch_invariance(op, a, batch_sizes=(1, 4, 16))
    return {
        "device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "repeat_0_ulp": repeat_exact and ulp["bit_exact"],
        "repeat_max_ulp": ulp["max_ulp"],
        "bf16_mm_batch_invariant_c1_c4_c16": inv["batch_invariant"],
        "batch_digests": inv["digests"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="0-ULP and batch-invariance checks for SM120/SM121 kernels."
    )
    parser.add_argument(
        "--self-test", action="store_true", help="Run GPU repeat and batch-invariance self-test."
    )
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(run_gpu_self_test(), indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
