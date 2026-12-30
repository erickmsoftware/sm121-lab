#!/usr/bin/env python3
"""Rescore full GSM8K completions from the FP4 KV cache case study.

Usage: python3 rescore.py nvfp4_cake.json nvfp4_triton.json bf16.json
Input files contain {"details": [{"i", "gold", "ok", "text"}, ...]}.
The first entry must correspond to the same problem in every file.
Prints scores and paired tests; writes rescored.json to the current directory.
"""

import json
import math
import os
import re
import sys


def parse(txt):
    cut = re.split(r"\n\s*(?:Problem:|Solve this math)", txt)[0]
    m = re.search(r"FINAL:\s*\$?(-?[\d,]*\.?\d+)", cut)
    if m:
        s = m.group(1).replace(",", "")
    else:
        nums = re.findall(r"-?\d[\d,]*\.?\d*", cut)
        if not nums:
            return None
        s = nums[-1].replace(",", "").rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    res = {}
    for path in sys.argv[1:]:
        lab = os.path.basename(path).replace(".json", "")
        with open(path) as f:
            details = json.load(f)["details"]
        rows = []
        for x in details:
            p = parse(x.get("text", ""))
            rows.append(
                {
                    "i": x["i"],
                    "gold": x["gold"],
                    "pred": p,
                    "ok": p is not None and abs(p - x["gold"]) < 1e-6,
                    "orig_ok": x["ok"],
                }
            )
        res[lab] = rows
        k, n = sum(r["ok"] for r in rows), len(rows)
        lo, hi = wilson(k, n)
        print(
            f"{lab}: rescored {k}/{n} = {k / n:.3f}; 95% CI [{lo:.3f}, {hi:.3f}]; "
            f"original scoring {sum(r['orig_ok'] for r in rows)}/{n}"
        )
    labs = list(res)
    for i in range(len(labs)):
        for j in range(i + 1, len(labs)):
            a, b = res[labs[i]], res[labs[j]]
            assert [x["i"] for x in a] == [x["i"] for x in b], "Problem indices differ"
            a_only = sum(x["ok"] and not y["ok"] for x, y in zip(a, b, strict=True))
            b_only = sum(y["ok"] and not x["ok"] for x, y in zip(a, b, strict=True))
            m = a_only + b_only
            tail = sum(math.comb(m, t) for t in range(min(a_only, b_only) + 1))
            p = min(1.0, 2 * tail / 2**m) if m else 1.0
            print(f"paired {labs[i]} vs {labs[j]}: {a_only} vs {b_only}; exact McNemar p = {p:.3f}")
    with open("rescored.json", "w") as f:
        json.dump(res, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
