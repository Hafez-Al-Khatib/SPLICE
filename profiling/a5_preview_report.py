#!/usr/bin/env python3
"""A5 preview report: quality cost of quantizing the *cold* experts (static hot set kept as shipped).

Inputs: traces from `gguf_moe.py trace --expert-bits B --hot-trace ... --hot-frac F` (same tokens, same device),
one with --expert-bits 0 as the baseline. Reports per-domain perplexity, greedy (argmax) agreement with the
baseline, and routing drift (identical expert sets per (layer, token) vs. the baseline).

  python -I profiling/a5_preview_report.py --base a5_base.npz --variant int2=a5_cold_int2.npz --variant int3=a5_cold_int3.npz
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


def ppl(tr: ma.RoutingTrace, dom: str) -> float:
    v = tr.select([dom]).nll
    return float(np.exp(np.nanmean(v)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--variant", action="append", required=True, help="NAME=trace.npz")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args(argv)
    base = ma.RoutingTrace.load(Path(args.base))
    doms = base.domains()
    out = {"model": base.model, "tokens": base.N, "domains": doms,
           "baseline": {"perplexity": {d: ppl(base, d) for d in doms}, "meta": base.meta.get("expert_fakequant")},
           "variants": {}}
    log("baseline PPL " + ", ".join(f"{d}={out['baseline']['perplexity'][d]:.3f}" for d in doms))
    for spec in args.variant:
        name, _, path = spec.partition("=")
        v = ma.RoutingTrace.load(Path(path))
        assert v.N == base.N, "variant must use the same tokens"
        same = (np.sort(v.topk_idx, -1) == np.sort(base.topk_idx, -1)).all(-1)   # [L, N]
        ov = (ma.multi_hot(v.topk_idx, base.num_experts) & ma.multi_hot(base.topk_idx, base.num_experts)).sum(-1)
        valid = ~np.isnan(base.nll)
        C20 = ma.capacity_from_fraction(0.2, base.num_experts)
        row = {"fakequant": v.meta.get("expert_fakequant"),
               "perplexity": {d: ppl(v, d) for d in doms},
               "argmax_agreement_vs_base": float((v.target_top1[valid] == base.target_top1[valid]).mean()),
               "routing_identical_sets_vs_base": float(same.mean()),
               "routing_identical_first_layer": float(same[0].mean()), "routing_identical_last_layer": float(same[-1].mean()),
               "routing_mean_overlap_of_k": float(ov.mean()), "routing_share_overlap_ge_k_minus_1": float((ov >= base.top_k - 1).mean()),
               "lru20_hit_base": ma.simulate_cache(base.topk_idx, base.num_experts, C20, "lru")["hit_rate"],
               "lru20_hit_variant_own_routing": ma.simulate_cache(v.topk_idx, base.num_experts, C20, "lru")["hit_rate"]}
        row["perplexity_ratio_vs_base"] = {d: row["perplexity"][d] / out["baseline"]["perplexity"][d] for d in doms}
        out["variants"][name] = row
        log(f"{name}: PPL " + ", ".join(f"{d}={row['perplexity'][d]:.3f} (x{row['perplexity_ratio_vs_base'][d]:.3f})" for d in doms)
            + f"; argmax agree {row['argmax_agreement_vs_base']:.3f}; routing identical {row['routing_identical_sets_vs_base']:.3f}")
    p = write_summary("phase1_a5_preview", {"status": "ok", **out}, sources=[Path(__file__), HERE / "gguf_moe.py"], tag=args.tag)
    log(f"summary -> {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
