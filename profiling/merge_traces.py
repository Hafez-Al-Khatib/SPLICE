#!/usr/bin/env python3
"""Merge domains from several routing traces of the same model into one trace (exact: routing is per sequence).

  python -I profiling/merge_traces.py --out merged.npz --model NAME \
      --take calib=traceA.npz --take gsm8k,humaneval=traceB.npz
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import moe_analysis as ma  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--take", action="append", required=True, help="DOMAIN[,DOMAIN...]=trace.npz")
    args = ap.parse_args(argv)
    parts = []
    for spec in args.take:
        doms, _, path = spec.partition("=")
        tr = ma.RoutingTrace.load(Path(path))
        parts.append(tr.select(doms.split(",")))
        print(f"{path}: took {doms} -> {parts[-1].N} tokens", flush=True)
    merged = ma.RoutingTrace.concat(parts, model=args.model)
    merged.save(Path(args.out))
    print(f"merged {merged.N} tokens, domains {merged.domains()} -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
