#!/usr/bin/env python3
"""Runtime-design questions answered from a routing trace (Phase-1 follow-up).

1. Partitioned (per-layer) vs. shared (global) Tier-1 LRU at the same total budget.
2. Router-lookahead prefetch at distance d = 1, 2, 3 (NVMe rounds take longer than one layer, so useful prefetch
   must start d layers ahead): demand misses (synchronous stalls) vs. total fetches (traffic).

  python -I profiling/extra_cache_analysis.py TRACE.npz [--tag NAME]
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import moe_analysis as ma  # noqa: E402
from splice_common import log, write_summary  # noqa: E402


def global_lru(idx_lnk: np.ndarray, E: int, capacity: int) -> dict:
    """One LRU over (layer, expert) keys, accessed in execution order (token-major, layer-minor)."""
    L, N, k = idx_lnk.shape
    cache: OrderedDict = OrderedDict()
    hits = 0
    for t in range(N):
        for l in range(L):
            for e in idx_lnk[l, t]:
                key = l * E + int(e)
                if key in cache:
                    hits += 1
                    cache.move_to_end(key)
                else:
                    cache[key] = None
            while len(cache) > capacity:
                cache.popitem(last=False)
    acc = L * N * k
    return {"hit_rate": hits / acc, "demand_misses_per_token": (acc - hits) / N, "capacity_entries": capacity}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args(argv)
    tr = ma.RoutingTrace.load(Path(args.trace))
    ev = tr.select([d for d in tr.domains() if d != "calib"])
    E, k, L = ev.num_experts, ev.top_k, ev.L
    out = {"model": tr.model, "eval_tokens": ev.N, "partitioned_vs_shared": {}, "router_prefetch_distance": {}}
    for f in (0.1, 0.2, 0.3):
        C = ma.capacity_from_fraction(f, E)
        t0 = time.perf_counter()
        part = ma.simulate_cache(ev.topk_idx, E, C, "lru")
        glob = global_lru(ev.topk_idx, E, C * L)
        out["partitioned_vs_shared"][f"cap{int(f*100)}"] = {
            "per_layer_lru_hit": part["hit_rate"], "global_lru_hit": glob["hit_rate"],
            "per_layer_demand_misses_per_token": part["demand_misses_per_token"],
            "global_demand_misses_per_token": glob["demand_misses_per_token"]}
        log(f"cap{int(f*100)}: per-layer LRU {part['hit_rate']:.3f} vs global LRU {glob['hit_rate']:.3f} ({time.perf_counter()-t0:.0f}s)")
    if ev.lookahead_idx is not None:
        D = ev.lookahead_idx.shape[0]
        for f in (0.1, 0.2, 0.3):
            C = ma.capacity_from_fraction(f, E)
            row = {"lru": ma.simulate_cache(ev.topk_idx, E, C, "lru")}
            for d in range(1, D + 1):
                pf = np.full((L, ev.N, k), -1, dtype=np.int64)
                pf[d:] = ev.lookahead_idx[d - 1, :L - d, :, :k]
                row[f"lru+router_d{d}"] = ma.simulate_cache(ev.topk_idx, E, C, "lru", prefetch=pf)
            out["router_prefetch_distance"][f"cap{int(f*100)}"] = {
                kk: {"demand_misses_per_token": v["demand_misses_per_token"], "fetches_per_token": v["fetches_per_token"],
                     "prefetch_precision": v["useful_prefetches"] / max(v["prefetch_fetches"], 1)} for kk, v in row.items()}
            log(f"cap{int(f*100)}: " + ", ".join(f"{kk} {v['demand_misses_per_token']:.1f}/{v['fetches_per_token']:.1f}"
                                                 for kk, v in row.items()))
    p = write_summary("phase1_extra_cache", {"status": "ok", **out}, sources=[Path(__file__), HERE / "moe_analysis.py"],
                      tag=args.tag)
    log(f"summary -> {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
