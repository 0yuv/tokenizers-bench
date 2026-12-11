#!/usr/bin/env python3
"""Summarize the interleaved A/B runs behind the negative result.

Parses criterion text output (the `ab_*.txt` files) and prints, per benchmark
cell, the medians of the base and patched runs, the empirical run-to-run spread
of the base runs, and the patch-versus-base ratio. The untouched WordPiece cells
act as the control that pins the noise floor.

Usage: python3 scripts/ab_summary.py ab_base_*.txt ab_patch_*.txt
"""

from __future__ import annotations

import glob
import re
import statistics
import sys
from pathlib import Path

SAMPLE = re.compile(r"^(\S+)\s+time:\s+\[([^\]]+)\]", re.MULTILINE)
QUANTITY = re.compile(r"([0-9.]+)\s*(ns|us|µs|ms|s)\b")
SCALE = {"ns": 1e-9, "us": 1e-6, "µs": 1e-6, "ms": 1e-3, "s": 1.0}


def parse(path: Path) -> dict[str, float]:
    """Cell -> median seconds for one criterion run."""
    out: dict[str, float] = {}
    text = path.read_text(errors="replace")
    for cell, body in SAMPLE.findall(text):
        quantities = QUANTITY.findall(body)
        if len(quantities) < 2:
            continue
        # [lower, median, upper]
        value, unit = quantities[1]
        out[cell] = float(value) * SCALE[unit]
    return out


def label(path: Path) -> str:
    name = path.name
    if "_base_" in name:
        return "base"
    if "_patch_" in name:
        return "patch"
    return "other"


def fmt(seconds: float) -> str:
    if seconds >= 1e-3:
        return f"{seconds * 1e3:.3f} ms"
    if seconds >= 1e-6:
        return f"{seconds * 1e6:.2f} µs"
    return f"{seconds * 1e9:.0f} ns"


def main(argv: list[str]) -> int:
    paths = [Path(p) for pattern in (argv or ["ab_base_*.txt", "ab_patch_*.txt"]) for p in glob.glob(pattern)]
    if not paths:
        print("no ab_*.txt files found", file=sys.stderr)
        return 1

    runs: dict[str, list[dict[str, float]]] = {"base": [], "patch": []}
    for path in sorted(paths):
        kind = label(path)
        if kind not in runs:
            continue
        data = parse(path)
        if data:
            runs[kind].append(data)

    cells = sorted(set().union(*[set(d) for d in runs["base"] + runs["patch"]]))
    print("| Cell | base median | base spread | patch median | patch/base |")
    print("|---|---|---|---|---|")

    control_spreads: list[float] = []
    affected: list[float] = []
    for cell in cells:
        base = [d[cell] for d in runs["base"] if cell in d]
        patch = [d[cell] for d in runs["patch"] if cell in d]
        if not base or not patch:
            continue
        base_med = statistics.median(base)
        patch_med = statistics.median(patch)
        spread = (max(base) - min(base)) / base_med if len(base) > 1 else float("nan")
        ratio = patch_med / base_med - 1.0
        (control_spreads if cell.startswith("wordpiece") else affected).append(abs(ratio))
        print(
            f"| {cell} | {fmt(base_med)} | ±{spread * 100:.1f}% | "
            f"{fmt(patch_med)} | {ratio * 100:+.2f}% |"
        )

    if control_spreads:
        print(f"\nControl (WordPiece, untouched code path): |change| up to "
              f"{max(control_spreads) * 100:.2f}%")
    if affected:
        print(f"Affected (byte-level) cells: |change| up to {max(affected) * 100:.2f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
