#!/usr/bin/env python3
"""Reproducible Blackwell SM120/SM121 memory bandwidth, GEMM, and CUDA Graph benchmark."""

from __future__ import annotations

import argparse
import json
import statistics
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _time_cuda(fn: Callable[[], None], warmup: int, iters: int) -> dict[str, float]:
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()

    samples = sorted(s.elapsed_time(e) for s, e in zip(starts, ends, strict=True))
    p90_idx = min(len(samples) - 1, int(round(0.9 * (len(samples) - 1))))
    return {
        "median_ms": round(statistics.median(samples), 6),
        "p90_ms": round(samples[p90_idx], 6),
        "min_ms": round(samples[0], 6),
    }


def bench_stream(warmup: int, iters: int) -> list[dict[str, Any]]:
    import torch

    results: list[dict[str, Any]] = []
    for size_mib in (64, 256, 1024):
        n_bytes = size_mib * 1024 * 1024
        n_elems = n_bytes // 4  # float32
        a = torch.ones(n_elems, device="cuda", dtype=torch.float32)
        b = torch.ones(n_elems, device="cuda", dtype=torch.float32)
        c = torch.empty(n_elems, device="cuda", dtype=torch.float32)
        alpha = 2.0

        copy_t = _time_cuda(lambda a=a, c=c: c.copy_(a), warmup=warmup, iters=iters)
        # Copy reads a + writes c (2 * n_bytes)
        copy_gibs = round((2 * n_bytes / (1024**3)) / (copy_t["median_ms"] / 1e3), 2)

        triad_t = _time_cuda(
            lambda a=a, b=b, c=c, alpha=alpha: torch.add(a, b, alpha=alpha, out=c),
            warmup=warmup,
            iters=iters,
        )
        # Triad reads a + b + writes c (3 * n_bytes)
        triad_gibs = round((3 * n_bytes / (1024**3)) / (triad_t["median_ms"] / 1e3), 2)

        results.append(
            {
                "size_mib": size_mib,
                "copy_median_ms": copy_t["median_ms"],
                "copy_p90_ms": copy_t["p90_ms"],
                "copy_gibs": copy_gibs,
                "triad_median_ms": triad_t["median_ms"],
                "triad_p90_ms": triad_t["p90_ms"],
                "triad_gibs": triad_gibs,
            }
        )
    return results


def bench_gemm(warmup: int, iters: int) -> list[dict[str, Any]]:
    import torch

    shapes = [
        (1, 4096, 4096),
        (4, 4096, 4096),
        (16, 4096, 4096),
        (1024, 4096, 4096),
        (4096, 4096, 4096),
        (16, 2048, 7168),
        (1024, 2048, 7168),
    ]
    results: list[dict[str, Any]] = []
    for dtype_name, dtype in (("bf16", torch.bfloat16), ("fp16", torch.float16)):
        for m, k, n in shapes:
            a = torch.randn((m, k), device="cuda", dtype=dtype)
            b = torch.randn((k, n), device="cuda", dtype=dtype)
            out = torch.empty((m, n), device="cuda", dtype=dtype)
            t = _time_cuda(
                lambda a=a, b=b, out=out: torch.mm(a, b, out=out),
                warmup=warmup,
                iters=iters,
            )
            flops = 2.0 * m * n * k
            tflops = round((flops / 1e12) / (t["median_ms"] / 1e3), 2)
            # Effective weight+act bytes assuming 2 bytes/elem
            rw_bytes = 2.0 * (m * k + k * n + m * n)
            eff_gibs = round((rw_bytes / (1024**3)) / (t["median_ms"] / 1e3), 2)
            results.append(
                {
                    "dtype": dtype_name,
                    "m": m,
                    "k": k,
                    "n": n,
                    "median_ms": t["median_ms"],
                    "p90_ms": t["p90_ms"],
                    "tflops": tflops,
                    "eff_gibs": eff_gibs,
                }
            )
    return results


def bench_cudagraph(warmup: int, iters: int, chain_len: int = 64) -> dict[str, Any]:
    import torch

    x = torch.ones((1024,), device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)

    def chain() -> None:
        buf_in, buf_out = x, y
        for _ in range(chain_len):
            torch.add(buf_in, 1.0, out=buf_out)
            buf_in, buf_out = buf_out, buf_in

    eager_t = _time_cuda(chain, warmup=warmup, iters=iters)

    # Warmup on side stream before capture
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(5):
            chain()
    torch.cuda.current_stream().wait_stream(s)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        chain()

    graph_t = _time_cuda(graph.replay, warmup=warmup, iters=iters)
    eager_us = round(eager_t["median_ms"] * 1e3, 2)
    graph_us = round(graph_t["median_ms"] * 1e3, 2)
    return {
        "chain_len": chain_len,
        "eager_median_us": eager_us,
        "graph_median_us": graph_us,
        "speedup": round(eager_us / graph_us, 2) if graph_us > 0 else None,
    }


def format_markdown(data: dict[str, Any]) -> str:
    cc = f"SM{data['compute_cap'][0]}{data['compute_cap'][1]}"
    hdr = (
        f"### {data['device']} ({cc}, PyTorch {data['torch_version']}, "
        f"CUDA {data['cuda_version']})"
    )
    lines = [
        hdr,
        "",
        "#### STREAM Bandwidth (`float32`)",
        "| Size (MiB) | Copy (GiB/s) | Copy med (ms) | Triad (GiB/s) | Triad med (ms) |",
        "|---:|---:|---:|---:|---:|",
    ]
    for r in data["stream"]:
        lines.append(
            f"| {r['size_mib']} | {r['copy_gibs']:.2f} | {r['copy_median_ms']:.4f} "
            f"| {r['triad_gibs']:.2f} | {r['triad_median_ms']:.4f} |"
        )
    lines += [
        "",
        "#### Dense GEMM (`torch.mm`)",
        "| Dtype | M | K | N | Median (ms) | TFLOPS | Eff. BW (GiB/s) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in data["gemm"]:
        lines.append(
            f"| `{r['dtype']}` | {r['m']} | {r['k']} | {r['n']} "
            f"| {r['median_ms']:.4f} | {r['tflops']:.2f} | {r['eff_gibs']:.2f} |"
        )
    cg = data["cudagraph"]
    lines += [
        "",
        f"#### CUDA Graph Launch Overhead ({cg['chain_len']}-op chain)",
        f"- Eager median: `{cg['eager_median_us']:.2f} µs`",
        (
            f"- CUDA Graph replay median: `{cg['graph_median_us']:.2f} µs` "
            f"(**{cg['speedup']:.2f}×** faster)"
        ),
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark GB10/SM121 STREAM, GEMM, and CUDA Graphs."
    )
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--out", type=Path, help="Optional JSON output path.")
    args = parser.parse_args()

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required for benchmarks/gpu_bandwidth_gemm.py")

    data: dict[str, Any] = {
        "schema_version": 1,
        "collected_at": datetime.now(UTC).isoformat(),
        "device": torch.cuda.get_device_name(0),
        "compute_cap": list(torch.cuda.get_device_capability(0)),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "warmup": args.warmup,
        "iters": args.iters,
        "stream": bench_stream(args.warmup, args.iters),
        "gemm": bench_gemm(args.warmup, args.iters),
        "cudagraph": bench_cudagraph(args.warmup, args.iters),
    }

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(format_markdown(data), end="")


if __name__ == "__main__":
    main()
