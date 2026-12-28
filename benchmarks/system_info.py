#!/usr/bin/env python3
"""Collect reproducible hardware, CUDA, PCIe/NVMe, and RoCE HCA metadata."""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _run(cmd: list[str]) -> str | None:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True, timeout=10)
        return out.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def collect_gpu() -> list[dict[str, Any]]:
    raw = _run(
        [
            "nvidia-smi",
            "--query-gpu=name,compute_cap,driver_version,memory.total",
            "--format=csv,noheader",
        ]
    )
    if not raw:
        return []
    gpus: list[dict[str, Any]] = []
    for line in raw.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 4:
            gpus.append(
                {
                    "name": parts[0],
                    "compute_cap": parts[1],
                    "driver_version": parts[2],
                    "memory_total": parts[3],
                }
            )
    return gpus


def collect_cuda_toolkit() -> str | None:
    nvcc_bin = "nvcc"
    if Path("/opt/cuda/bin/nvcc").exists() and not _run(["which", "nvcc"]):
        nvcc_bin = "/opt/cuda/bin/nvcc"
    raw = _run([nvcc_bin, "--version"])
    if not raw:
        return None
    m = re.search(r"release\s+([\d.]+),\s*V([\d.]+)", raw)
    return m.group(0) if m else raw.splitlines()[-1]


def collect_nvme() -> list[dict[str, Any]]:
    devices: list[dict[str, Any]] = []
    sys_block = Path("/sys/block")
    if not sys_block.exists():
        return devices
    for entry in sorted(sys_block.glob("nvme*n*")):
        if "p" in entry.name.split("n", 1)[-1]:
            continue
        dev_dir = entry / "device"
        size_sectors = _read_text(entry / "size")
        size_gib = (
            round(int(size_sectors) * 512 / (1024**3), 2)
            if size_sectors and size_sectors.isdigit()
            else None
        )
        devices.append(
            {
                "name": entry.name,
                "model": _read_text(dev_dir / "model"),
                "size_gib": size_gib,
                "current_link_speed": _read_text(dev_dir / "device" / "current_link_speed")
                or _read_text(dev_dir / "current_link_speed"),
                "current_link_width": _read_text(dev_dir / "device" / "current_link_width")
                or _read_text(dev_dir / "current_link_width"),
                "max_link_speed": _read_text(dev_dir / "device" / "max_link_speed")
                or _read_text(dev_dir / "max_link_speed"),
                "max_link_width": _read_text(dev_dir / "device" / "max_link_width")
                or _read_text(dev_dir / "max_link_width"),
            }
        )
    return devices


def collect_roce_hcas() -> list[str]:
    raw = _run(["ibv_devinfo", "-l"])
    if not raw:
        return []
    return [line.strip() for line in raw.splitlines()[1:] if line.strip()]


def collect_memory_gib() -> float | None:
    meminfo = _read_text(Path("/proc/meminfo"))
    if not meminfo:
        return None
    m = re.search(r"MemTotal:\s+(\d+)\s+kB", meminfo)
    return round(int(m.group(1)) / (1024**2), 2) if m else None


def collect_system_info() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "collected_at": datetime.now(UTC).isoformat(),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "mem_total_gib": collect_memory_gib(),
        },
        "gpus": collect_gpu(),
        "cuda_toolkit": collect_cuda_toolkit(),
        "nvme_devices": collect_nvme(),
        "roce_hcas": collect_roce_hcas(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect SM120/SM121 host, GPU, NVMe, and RoCE specs."
    )
    parser.add_argument("--out", type=Path, help="Optional JSON output path.")
    args = parser.parse_args()

    info = collect_system_info()
    text = json.dumps(info, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"Wrote system info to {args.out}")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
