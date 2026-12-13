#!/usr/bin/env python3
"""Stage-1 analyses for SPLICE design v2 (docs/notebooklm/07 items O1-O4), from existing routing traces.

  spec     acceptance-aware speculative windows: fixed K, adaptive K (alpha EMA, draft-confidence stop)
           and causal window truncation.  Uses real draft acceptance when --draft is given
           (from draft_confidence.py), otherwise iid acceptance at --alphas.
  staging  router-lookahead prefetch at widths m (top-m predictions) inserted at the MRU end of the LRU,
           at its cold end (LRU-insertion policy), or into a separate staging ring, all at the same
           total capacity, against plain LRU.
  gate     Gate-1 locality re-scored with capacity in units of k (C/k = 1..4) next to the original %E.

  python -I profiling/stage1_analysis.py spec TRACE.npz [--draft TRACE_draft.npz]
  python -I profiling/stage1_analysis.py staging TRACE.npz
  python -I profiling/stage1_analysis.py gate TRACE.npz [TRACE.npz ...]

I/O time uses the Phase-2 fit (round = 0.406 ms + M x B / 5.17 GB/s) with IQ2_XXS-sized experts, so it
is a *model*.  Window overhead (verify compute per window) is reported as a sweep because it is not
measured yet.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import moe_analysis as ma  # noqa: E402
import spec_sim as ss  # noqa: E402
from splice_common import log, peak_rss_bytes, write_summary  # noqa: E402

RESULTS = HERE.parent / "results" / "raw"
SOURCES = [Path(__file__), HERE / "spec_sim.py", HERE / "moe_analysis.py"]
OVERHEADS_MS = (0.0, 5.0, 10.0, 20.0)


def shape_for(trace: Path, summary: Path | None = None) -> dict:
    """Model shape recorded by the Phase-1 summary that produced this trace."""
    files = [summary] if summary else sorted(RESULTS.glob("phase1_moe_locality_*.json"))
    for f in files:
        with f.open(encoding="utf-8") as fp:
            d = json.load(fp)
        if d.get("trace_file") == trace.name and d.get("model", {}).get("shape", {}).get("hidden_size"):
            return {**d["model"]["shape"], "summary": Path(f).name, "model_name": d["model"]["name"]}
    raise SystemExit(f"no phase1 summary with trace_file == {trace.name} and a model shape")


def load(trace: Path, summary: Path | None = None):
    tr = ma.RoutingTrace.load(trace)
    ev = tr.select([d for d in tr.domains() if d != "calib"])
    cal = tr.select(["calib"])
    sh = shape_for(trace, summary)
    eb = ma.expert_bytes(sh["hidden_size"], sh["expert_intermediate_size"])
    return tr, ev, cal, sh, eb


def capacities(E: int, k: int) -> dict:
    return {"cap20": ma.capacity_from_fraction(0.2, E), "k3": ss.capacity_in_k(3, k, E)}


def rel(x: dict, base: dict) -> dict:
    return {f: (x[f] / base[f] - 1) if base[f] else None
            for f in ("fetches_per_token", "rounds_per_token", "io_ms_per_token")}


def with_overheads(r: dict) -> dict:
    r["time_ms_per_token_by_overhead"] = {f"{o:g}ms": r["io_ms_per_token"] + o / r["tokens_per_window"]
                                          for o in OVERHEADS_MS}
    return r


def load_rejected(path, trace, draft, ev, agree):
    expected = ~agree
    expected[ev.seq_offsets[1:] - 1] = False
    expected = np.flatnonzero(expected) + 1
    with np.load(path, allow_pickle=False) as z:
        idx = z["topk_idx"]
        if (z["trace_file"].item() != trace.name or z["draft_file"].item() != Path(draft).name
                or not np.array_equal(z["eval_offsets"], ev.seq_offsets)
                or not np.array_equal(z["positions"], expected)
                or idx.shape != (ev.L, expected.size, ev.top_k)
                or not np.issubdtype(idx.dtype, np.integer)
                or (idx < 0).any() or (idx >= ev.num_experts).any()):
            raise SystemExit("rejected routing does not match the trace and draft")
        measured = np.zeros((ev.L, ev.N, ev.num_experts), dtype=bool)
        measured[:, expected, :] = ma.multi_hot(idx, ev.num_experts)
        return measured


# --------------------------------------------------------------------------------------------------

def cmd_spec(args) -> dict:
    trace = Path(args.trace)
    tr, ev, cal, sh, eb = load(trace, args.shape_summary)
    E, k, L = ev.num_experts, ev.top_k, ev.L
    cost = ss.IOCost(eb["int2_iq2xxs"])
    A = ma.multi_hot(ev.topk_idx, E)
    Acal = ma.multi_hot(cal.topk_idx, E)
    measured = None
    out = {"model": tr.model, "trace_file": trace.name, "shape_source": sh["summary"], "eval_tokens": ev.N,
           "bytes_per_expert_iq2": eb["int2_iq2xxs"], "io_model": {"t0_s": cost.t0_s, "bw_Bps": cost.bw_bps},
           "overheads_ms": list(OVERHEADS_MS), "capacities": {}}
    if args.draft:
        z = np.load(args.draft)
        if not np.array_equal(z["eval_offsets"], ev.seq_offsets) or not np.array_equal(z["target_top1"], ev.target_top1):
            raise SystemExit("draft file does not match the trace's evaluation tokens")
        agree_sets = {"real": ss.acceptance_vector(z["draft_top1"], z["target_top1"], z["eval_offsets"])}
        conf = z["draft_p"].astype(np.float32)
        out["acceptance_source"] = {"draft_file": Path(args.draft).name,
                                    "alpha": float(np.delete(agree_sets["real"], ev.seq_offsets[1:] - 1).mean())}
        if args.rejected_routing:
            measured = load_rejected(args.rejected_routing, trace, args.draft, ev, agree_sets["real"])
            out["rejected_routing_file"] = Path(args.rejected_routing).name
    else:
        rng = np.random.default_rng(0)
        u = rng.random(ev.N)
        agree_sets = {f"iid{a:g}": ss.acceptance_vector((u < a).astype(int), np.ones(ev.N, int), ev.seq_offsets)
                      for a in args.alphas}
        conf = None
        out["acceptance_source"] = {"iid_alphas": list(args.alphas), "seed": 0}
    for cname, C in capacities(E, k).items():
        t0 = time.perf_counter()
        res = {"C": C, "C_over_k": C / k}
        allacc = np.ones(ev.N, bool)
        res["alpha1_fixed"] = {f"K{K}": with_overheads(ss.simulate_speculative(A, ev.seq_offsets, allacc, C, cost,
                                                                                 "fixed", K=K)) for K in range(1, 6)}
        table = ss.per_k_cost_table(Acal, cal.seq_offsets, C, cost, Kmax=5)
        res["calib_io_s_per_window"] = {str(K): v for K, v in table.items()}
        alt = ss.substitute_positions(ev.seq_offsets, ev.seq_domain, seed=0)
        runs = [(f"{an}_{rm}", ag, (None if rm == "optimistic" else alt), None)
                for an, ag in agree_sets.items() for rm in ("optimistic", "pessimistic")]
        if measured is not None:
            runs.append(("real_measured", agree_sets["real"], alt, measured))
        for aname, agree, alt_r, first in runs:
            if first is not None:
                description = "measured first rejection; later positions use same-domain substitutes"
            elif alt_r is None:
                description = "correct token's routing (optimistic)"
            else:
                description = "random token of another same-domain sequence (pessimistic)"
            blk = {"rejected_draft_routing": description}
            sim = lambda **kw: with_overheads(ss.simulate_speculative(  # noqa: E731
                A, ev.seq_offsets, agree, C, cost, alt=alt_r, first_rejected=first, **kw))
            fixed = {K: sim(policy="fixed", K=K) for K in range(1, 6)}
            base = fixed[1]
            blk["fixed"] = {f"K{K}": {**r, "vs_K1": rel(r, base)} for K, r in fixed.items()}
            blk["alpha_ema"] = {}
            for o in OVERHEADS_MS:
                r = sim(policy="alpha_ema", Kmax=5, cost_table=table, window_overhead_s=o / 1e3)
                blk["alpha_ema"][f"{o:g}ms"] = {**r, "vs_K1": rel(r, base)}
            if conf is not None:
                for pol in ("conf_stop", "truncate"):
                    blk[pol] = {}
                    for th in args.thetas:
                        r = sim(policy=pol, Kmax=5, conf=conf, theta=th)
                        blk[pol][f"theta{th:g}"] = {**r, "vs_K1": rel(r, base)}
            res[aname] = blk
            log(f"{cname} C={C} {aname}: K1 {base['fetches_per_token']:.1f} fetch/tok; bytes/rounds/io vs K1: "
                + ", ".join(f"K{K} {blk['fixed'][f'K{K}']['vs_K1']['fetches_per_token']:+.0%}"
                            f"/{blk['fixed'][f'K{K}']['vs_K1']['rounds_per_token']:+.0%}"
                            f"/{blk['fixed'][f'K{K}']['vs_K1']['io_ms_per_token']:+.0%}" for K in range(2, 6)))
        out["capacities"][cname] = res
        log(f"{cname}: {time.perf_counter() - t0:.0f}s")
    return out


def cmd_staging(args) -> dict:
    trace = Path(args.trace)
    tr, ev, cal, sh, eb = load(trace)
    E, k, L = ev.num_experts, ev.top_k, ev.L
    if ev.lookahead_idx is None:
        raise SystemExit("trace has no router-lookahead predictions")
    m_max = ev.lookahead_idx.shape[-1]
    out = {"model": tr.model, "trace_file": trace.name, "eval_tokens": ev.N, "admission": "rank-based top-m_admit "
           "(the trace keeps ranked lookahead ids, not router probabilities)", "capacities": {}}
    for cname, Ctot in capacities(E, k).items():
        t0 = time.perf_counter()
        res = {"C_total": Ctot, "C_over_k": Ctot / k}
        lru = ss.simulate_staged(ev.topk_idx, E, Ctot, 0, None, 0)
        res["lru"] = lru
        widths = sorted({1, 2, max(1, k // 2), min(k, m_max)})
        res["prefetch_widths"] = widths
        for d in (1, 2):
            pf = ss.lookahead_pred(ev.lookahead_idx, d, L, min(k, m_max))
            for m in widths:
                u = ma.simulate_cache(ev.topk_idx, E, Ctot, "lru", prefetch=pf[..., :m])
                res[f"mru_prefetch_d{d}_m{m}"] = {"demand_misses_per_token": u["demand_misses_per_token"],
                                                  "fetches_per_token": u["fetches_per_token"],
                                                  "prefetch_precision": u["useful_prefetches"] / max(u["prefetch_fetches"], 1)}
                if d == 1:
                    res[f"lowprio_prefetch_d1_m{m}"] = ss.simulate_lowprio(ev.topk_idx, E, Ctot, pf, m)
            log(f"{cname} C={Ctot} d={d}: " + ", ".join(
                f"m{m} {res[f'mru_prefetch_d{d}_m{m}']['demand_misses_per_token']:.1f}/"
                f"{res[f'mru_prefetch_d{d}_m{m}']['fetches_per_token']:.1f}" for m in widths)
                + f" (LRU {lru['demand_misses_per_token']:.1f})")
        grid = {}
        S_vals = sorted({s for s in (max(1, k // 2), k, 2 * k) if 1 <= s < Ctot})
        m_vals = sorted({m for m in (max(1, k // 4), max(1, k // 2), k) if m <= m_max})
        for d in (1, 2):
            for S in S_vals:
                pred = ss.lookahead_pred(ev.lookahead_idx, d, L, max(m_vals))
                for m in m_vals:
                    r = ss.simulate_staged(ev.topk_idx, E, Ctot - S, S, pred, m)
                    grid[f"d{d}_S{S}_m{m}"] = r
        res["staged"] = grid
        ok = {kk: v for kk, v in grid.items() if v["fetches_per_token"] <= lru["fetches_per_token"] * 1.0001}
        best_any = min(grid.items(), key=lambda kv: kv[1]["demand_misses_per_token"]) if grid else None
        best_ok = min(ok.items(), key=lambda kv: kv[1]["demand_misses_per_token"]) if ok else None
        res["best_demand_any_traffic"] = best_any[0] if best_any else None
        res["best_demand_traffic_le_lru"] = best_ok[0] if best_ok else None
        for tag, b in (("any", best_any), ("traffic<=LRU", best_ok)):
            if b:
                log(f"{cname} C={Ctot}: best staged ({tag}) {b[0]}: demand {b[1]['demand_misses_per_token']:.1f} "
                    f"(LRU {lru['demand_misses_per_token']:.1f}), total {b[1]['fetches_per_token']:.1f}")
        log(f"{cname}: {time.perf_counter() - t0:.0f}s")
        out["capacities"][cname] = res
    return out


def cmd_gate(args) -> dict:
    out = {"definition": {
        "C_over_k": "cache slots per layer divided by experts per token",
        "lift_over_uniform": "1 - miss_rate / (1 - C/E): share of misses avoided beyond what capacity alone "
                             "gives under uniform routing (0 = no locality, 1 = no misses)"}, "models": {}}
    for t in args.traces:
        trace = Path(t)
        tr, ev, cal, sh, eb = load(trace)
        E, k = ev.num_experts, ev.top_k
        cc = ma.expert_counts(cal.topk_idx, E)
        rows = {}
        for c in (1, 2, 3, 4):
            C = ss.capacity_in_k(c, k, E)
            if C >= E:
                rows[f"C{c}k"] = {"C": C, "note": "capacity >= E (whole layer fits)"}
                continue
            lru = ma.simulate_cache(ev.topk_idx, E, C, "lru")["hit_rate"]
            st = ma.simulate_cache(ev.topk_idx, E, C, "static", static_sets=ma.static_hot_sets(cc, C))["hit_rate"]
            uni = C / E
            rows[f"C{c}k"] = {"C": C, "C_over_E": uni, "lru_hit": lru, "static_heldout_hit": st,
                              "lru_lift_over_uniform": 1 - (1 - lru) / (1 - uni),
                              "static_lift_over_uniform": 1 - (1 - st) / (1 - uni)}
        s20 = json.load(open(RESULTS / sh["summary"], encoding="utf-8")).get("gate1", {})
        out["models"][tr.model] = {"E": E, "k": k, "k_over_E": k / E, "by_C_over_k": rows,
                                   "original_gate1": {kk: s20.get(kk) for kk in (
                                       "static_hot20_hit_rate", "lru20_hit_rate", "static_skew_pass",
                                       "dynamic_locality_pass", "dedup_pass", "gate1_pass")}}
        log(f"{tr.model}: " + ", ".join(f"{kk} LRU {v['lru_hit']:.3f} (lift {v['lru_lift_over_uniform']:.2f})"
                                        for kk, v in rows.items() if "lru_hit" in v))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("spec")
    a.add_argument("trace")
    a.add_argument("--draft", default=None)
    a.add_argument("--rejected-routing", help="measured first-rejection NPZ (requires --draft)")
    a.add_argument("--shape-summary", type=Path, help="Phase-1 summary stored outside the repository")
    a.add_argument("--alphas", type=float, nargs="*", default=[0.6, 0.754, 0.9])
    a.add_argument("--thetas", type=float, nargs="*", default=[0.1, 0.2, 0.4, 0.6, 0.8])
    a.add_argument("--tag", default=None)
    b = sub.add_parser("staging")
    b.add_argument("trace")
    b.add_argument("--tag", default=None)
    g = sub.add_parser("gate")
    g.add_argument("traces", nargs="+")
    g.add_argument("--tag", default=None)
    args = ap.parse_args(argv)
    if args.cmd == "spec" and args.rejected_routing and not args.draft:
        a.error("--rejected-routing requires --draft")
    t0 = time.perf_counter()
    payload = {"spec": cmd_spec, "staging": cmd_staging, "gate": cmd_gate}[args.cmd](args)
    payload = {"status": "ok", "analysis": args.cmd, **payload,
               "timing": {"total_wall_s": time.perf_counter() - t0}, "memory": {"peak_rss_bytes": peak_rss_bytes()}}
    tag = args.tag or (Path(args.trace).stem.split("_2026")[0] if args.cmd != "gate" else "all")
    kind = f"stage1_{args.cmd}"
    if args.cmd == "spec" and args.rejected_routing:
        kind = "stage1_rejected_routing"
        model_tag = payload["model"].split("/")[-1].removesuffix("-A2.7B")
        tag = f"{model_tag}_{args.tag}" if args.tag else model_tag
    p = write_summary(kind, payload, sources=SOURCES, tag=tag)
    log(f"summary -> {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
