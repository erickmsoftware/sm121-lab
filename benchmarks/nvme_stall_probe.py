#!/usr/bin/env python3
"""Zero-dependency Linux /proc/diskstats NVMe delta profiler for LLM offload stalls."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SECTOR_BYTES = 512


@dataclass(frozen=True)
class DiskStat:
    name: str
    reads_completed: int
    sectors_read: int
    read_ms: int
    writes_completed: int
    sectors_written: int
    write_ms: int
    io_in_progress: int
    io_ms: int
    weighted_io_ms: int


def parse_diskstats(text: str) -> dict[str, DiskStat]:
    """Parse Linux /proc/diskstats into a device-name -> DiskStat mapping."""
    stats: dict[str, DiskStat] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 14:
            continue
        name = parts[2]
        stats[name] = DiskStat(
            name=name,
            reads_completed=int(parts[3]),
            sectors_read=int(parts[5]),
            read_ms=int(parts[6]),
            writes_completed=int(parts[7]),
            sectors_written=int(parts[9]),
            write_ms=int(parts[10]),
            io_in_progress=int(parts[11]),
            io_ms=int(parts[12]),
            weighted_io_ms=int(parts[13]),
        )
    return stats


def compute_delta(before: DiskStat, after: DiskStat, elapsed_s: float) -> dict[str, Any]:
    """Compute throughput, IOPS, and cumulative wait-time deltas between two snapshots."""
    elapsed = max(elapsed_s, 1e-9)
    reads = after.reads_completed - before.reads_completed
    writes = after.writes_completed - before.writes_completed
    read_bytes = (after.sectors_read - before.sectors_read) * SECTOR_BYTES
    write_bytes = (after.sectors_written - before.sectors_written) * SECTOR_BYTES
    read_ms = after.read_ms - before.read_ms
    write_ms = after.write_ms - before.write_ms
    io_ms = after.io_ms - before.io_ms
    weighted_io_ms = after.weighted_io_ms - before.weighted_io_ms

    return {
        "device": before.name,
        "elapsed_s": round(elapsed_s, 4),
        "reads_completed": reads,
        "writes_completed": writes,
        "read_iops": round(reads / elapsed, 2),
        "write_iops": round(writes / elapsed, 2),
        "read_mib": round(read_bytes / (1024**2), 3),
        "write_mib": round(write_bytes / (1024**2), 3),
        "read_mib_s": round((read_bytes / (1024**2)) / elapsed, 2),
        "write_mib_s": round((write_bytes / (1024**2)) / elapsed, 2),
        "read_wait_ms": read_ms,
        "write_wait_ms": write_ms,
        "avg_read_ms": round(read_ms / reads, 4) if reads > 0 else 0.0,
        "avg_write_ms": round(write_ms / writes, 4) if writes > 0 else 0.0,
        "busy_ms": io_ms,
        "weighted_io_ms": weighted_io_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure /proc/diskstats deltas for an NVMe device."
    )
    parser.add_argument("--device", default="nvme0n1", help="Block device name in /proc/diskstats.")
    parser.add_argument(
        "--seconds", type=float, default=2.0, help="Sampling window when no command is passed."
    )
    parser.add_argument("--out", type=Path, help="Optional JSON output path.")
    parser.add_argument(
        "command", nargs=argparse.REMAINDER, help="Optional command after '--' to profile."
    )
    args = parser.parse_args()

    diskstats_path = Path("/proc/diskstats")
    if not diskstats_path.exists():
        raise SystemExit("/proc/diskstats not available on this OS (run on Linux).")

    cmd = args.command
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]

    snap0 = parse_diskstats(diskstats_path.read_text(encoding="utf-8"))
    if args.device not in snap0:
        raise SystemExit(f"Device '{args.device}' not found in /proc/diskstats")

    t0 = time.monotonic()
    exit_code = 0
    if cmd:
        exit_code = subprocess.call(cmd)
    else:
        time.sleep(args.seconds)
    elapsed = time.monotonic() - t0

    snap1 = parse_diskstats(diskstats_path.read_text(encoding="utf-8"))
    delta = compute_delta(snap0[args.device], snap1[args.device], elapsed)
    if cmd:
        delta["command"] = cmd
        delta["exit_code"] = exit_code

    text = json.dumps(delta, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")
    if exit_code:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
