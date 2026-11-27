#!/usr/bin/env python3
"""Bootstrap 95% confidence intervals (over evaluation sequences) for the headline Phase-1 metrics.

Per-sequence statistics are computed once on the full evaluation stream (caches stay warm across sequences, as in
the main analysis); sequences are then resampled with replacement.

  python -I profiling/bootstrap_ci.py TRACE.npz [--reps 2000] [--tag NAME]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import moe_analysis as ma  # noqa: E402
from splice_common import log, write_summary  # noqa: E402


def per_seq(values_per_token: np.ndarray, offs: np.ndarray) -> np.ndarray:
    return np.array([values_per_token[offs[i]:offs[i + 1]].sum() for i in range(len(offs) - 1)], dtype=np.float64)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace")
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--frac", type=float, default=0.2)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args(argv)
    tr = ma.RoutingTrace.load(Path(args.trace))
    calib = tr.select(["calib"])
    ev = tr.select([d for d in tr.domains() if d != "calib"])
    E, k, L, N = ev.num_experts, ev.top_k, ev.L, ev.N
    offs = ev.seq_offsets
    C = ma.capacity_from_fraction(args.frac, E)
    denom_tok = L * k                                   # accesses per token
    stats = {}                                          # name -> (numerator per seq, denominator per seq)
    th = np.zeros(N, np.int64)
    ma.simulate_cache(ev.topk_idx, E, C, "lru", token_hits=th)
    stats[f"lru_hit_cap{int(args.frac*100)}"] = (per_seq(th, offs), np.diff(offs) * denom_tok)
    hot = ma.static_hot_sets(ma.expert_counts(calib.topk_idx, E), C)
    ma.simulate_cache(ev.topk_idx, E, C, "static", static_sets=hot, token_hits=th)
    stats[f"static_hit_cap{int(args.frac*100)}"] = (per_seq(th, offs), np.diff(offs) * denom_tok)
    # K=4 dedup: unique experts per window, per sequence
    num, den = [], []
    for s in range(len(ev.seq_domain)):
        a, b = int(offs[s]), int(offs[s + 1])
        n = (b - a) // 4
        A = ma.multi_hot(ev.topk_idx[:, a:a + n * 4], E).reshape(L, n, 4, E).any(2).sum(-1)
        num.append(float(A.sum()))
        den.append(float(L * n * 4 * k))
    stats["R_dedup_K4"] = (np.array(num), np.array(den))
    # d=1 lookahead recall at budget k: router and Markov
    truth = ma.multi_hot(ev.topk_idx[1:], E)
    li = np.arange(L - 1)[:, None, None]
    ti = np.arange(N)[None, :, None]
    if ev.lookahead_idx is not None:
        rp = ev.lookahead_idx[0, :L - 1, :, :k].astype(np.int64)
        hit_r = truth[li, ti, rp].sum(axis=(0, 2))
        stats["router_recall_d1"] = (per_seq(hit_r, offs), np.diff(offs) * (L - 1) * k)
    P = ma.markov_probs(ma.markov_counts(calib.topk_idx, E, 1))
    mp = ma.markov_predict(P, ev.topk_idx, k)
    hit_m = truth[li, ti, mp].sum(axis=(0, 2))
    stats["markov_recall_d1"] = (per_seq(hit_m, offs), np.diff(offs) * (L - 1) * k)

    rng = np.random.default_rng(0)
    S = len(offs) - 1
    out = {"model": tr.model, "eval_sequences": S, "reps": args.reps, "metrics": {}}
    for name, (nu, de) in stats.items():
        point = float(nu.sum() / de.sum())
        idx = rng.integers(0, S, size=(args.reps, S))
        boot = nu[idx].sum(1) / de[idx].sum(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        out["metrics"][name] = {"point": point, "ci95": [float(lo), float(hi)]}
        log(f"{name:20s} {point:.4f}  95% CI [{lo:.4f}, {hi:.4f}]")
    p = write_summary("phase1_bootstrap_ci", {"status": "ok", **out}, sources=[Path(__file__), HERE / "moe_analysis.py"],
                      tag=args.tag)
    log(f"summary -> {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
