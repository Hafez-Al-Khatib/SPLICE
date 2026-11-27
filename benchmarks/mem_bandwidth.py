#!/usr/bin/env python3
"""LPDDR5X bandwidth as seen by the CPU (torch, all threads) and the iGPU (torch XPU), plus host<->XPU copies.

Bounded: 1 GiB buffers, a few repetitions, no disk I/O. Writes a JSON line to stdout and, with --summary,
a provenance-stamped results/raw/ file. Run with any torch; XPU parts need a torch+xpu build.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def bench(fn, nbytes, reps=8, sync=lambda: None):
    fn(); sync()
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); sync(); best = min(best, time.perf_counter() - t0)
    return nbytes / best / 1e9


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gib", type=float, default=1.0)
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args(argv)
    import torch
    n = int(args.gib * (1 << 30)) // 4
    out = {"torch": torch.__version__, "buffer_gib": args.gib, "cpu_threads": torch.get_num_threads()}
    a = torch.empty(n, dtype=torch.float32).fill_(1.0)
    b = torch.empty_like(a)
    out["cpu_copy_GBps"] = bench(lambda: b.copy_(a), 2 * a.numel() * 4)          # read + write
    out["cpu_read_GBps"] = bench(lambda: a.sum(), a.numel() * 4)                  # read-only reduction
    out["cpu_triad_GBps"] = bench(lambda: torch.add(a, b, alpha=2.0, out=b), 3 * a.numel() * 4)
    if getattr(torch, "xpu", None) is not None and torch.xpu.is_available():
        s = torch.xpu.synchronize
        x = torch.empty(n, dtype=torch.float32, device="xpu").fill_(1.0)
        y = torch.empty_like(x)
        out["xpu_device"] = torch.xpu.get_device_name(0)
        out["xpu_copy_GBps"] = bench(lambda: y.copy_(x), 2 * x.numel() * 4, sync=s)
        out["xpu_read_GBps"] = bench(lambda: x.sum(), x.numel() * 4, sync=s)
        out["xpu_triad_GBps"] = bench(lambda: torch.add(x, y, alpha=2.0, out=y), 3 * x.numel() * 4, sync=s)
        hp = torch.empty(n, dtype=torch.float32, pin_memory=True).fill_(1.0)
        out["host_pinned_to_xpu_GBps"] = bench(lambda: x.copy_(hp, non_blocking=True), x.numel() * 4, sync=s)
        out["xpu_to_host_pinned_GBps"] = bench(lambda: hp.copy_(x, non_blocking=True), x.numel() * 4, sync=s)
        out["host_pageable_to_xpu_GBps"] = bench(lambda: x.copy_(a), x.numel() * 4, sync=s)
    print(json.dumps(out))
    if args.summary:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "profiling"))
        from splice_common import write_summary
        print(write_summary("phase2_mem_bandwidth", {"status": "ok", **out}, sources=[Path(__file__)],
                            tag="xpu" if "xpu_copy_GBps" in out else "cpu"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
