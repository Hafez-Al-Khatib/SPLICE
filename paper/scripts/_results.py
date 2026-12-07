"""Pick result files by their recorded creation time, not by file-name order.

Lexicographic order breaks as soon as a tagged name (``phase1_moe_locality_<tag>_<utc>.json``) sorts past
another tag's newer file, so every paper script selects with ``latest`` instead.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path


def candidates(pattern: str, exclude: tuple[str, ...] = (), ok_only: bool = True) -> list[tuple[str, Path, dict]]:
    out = []
    for f in glob.glob(pattern):
        p = Path(f)
        if any(x in p.name for x in exclude):
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        status = str(d.get("status", "ok")).lower()
        if ok_only and (status.startswith("fail") or "FAILED" in p.name):
            continue
        if d.get("paper_timing_eligible") is False or d.get("virtualized_io") is True:
            continue  # functional-only runs (e.g. WSL2) never feed paper timing figures
        out.append((str(d.get("created_utc", "")), p, d))
    return sorted(out, key=lambda t: (t[0], t[1].name))


def latest(pattern: str, exclude: tuple[str, ...] = (), ok_only: bool = True) -> tuple[Path, dict] | None:
    c = candidates(pattern, exclude, ok_only)
    return (c[-1][1], c[-1][2]) if c else None
