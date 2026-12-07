#!/usr/bin/env python3
"""SPLICE Phase 1 — empirical MoE locality profiler (Gate 1).

Measures, on a natively sparse MoE checkpoint (no fine-tuning, no learned predictors):
  1. expert-activation skew and Tier-1 cache hit rates at 10/20/30 % hot-expert capacity
     (static calibrated hot set, LRU, LFU, Belady-OPT upper bound),
  2. empirical cross-layer Markov transition tables P(E_{l+d} | E_l) and their predictive power vs.
     a popularity prior and the model's own router applied ahead of time (router lookahead),
  3. multi-token expert de-duplication for speculative windows K in {1,2,4,8,16}, co-simulated
     with the Tier-1 cache (fetches/token, synchronous I/O rounds/token),
  4. CPU control-plane cost per layer (router GEMV, top-k, dedup, Markov lookup, cache lookup)
     against the 0.2 ms/layer budget,
and writes one JSON summary to results/raw/ (trace .npz goes to the run dir, /tmp/splice_runs).

Examples:
  python -I profiling/profile_moe_locality.py --dry-run
  python -I profiling/profile_moe_locality.py --model granite-1b-a400m --max-batches 1 --eval-tokens 1024 --calib-tokens 1024
  python -I profiling/profile_moe_locality.py --model qwen1.5-moe-a2.7b --draft-model qwen2.5-0.5b
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # sibling modules (the script runs with python -I)

import numpy as np  # noqa: E402

import moe_analysis as ma  # noqa: E402
from splice_common import log, peak_rss_bytes, run_dir, utc_stamp, write_summary  # noqa: E402

FRACS = (0.1, 0.2, 0.3)
EVAL_DOMAINS = ("wikitext2", "gsm8k", "humaneval")


# --------------------------------------------------------------------------------------------------
# CPU control-plane micro-benchmark (Python/numpy = pessimistic upper bound for a C++ runtime)
# --------------------------------------------------------------------------------------------------
def cpu_control_plane_bench(gate_w: np.ndarray | None, P: np.ndarray | None, E: int, k: int, H: int,
                            Ks=(1, 4, 5, 8), iters: int = 3000) -> dict:
    import time as _t
    rng = np.random.default_rng(0)
    W = gate_w.astype(np.float32) if gate_w is not None else rng.standard_normal((E, H)).astype(np.float32)
    Pm = P.astype(np.float32) if P is not None else rng.random((E, E)).astype(np.float32)
    resident = rng.random(E) < 0.3
    try:
        import torch
        torch_threads = torch.get_num_threads()
        torch.set_num_threads(1)
    except Exception:
        torch = None
    try:  # a control plane runs on one core: keep BLAS from spawning a thread team for tiny GEMVs
        from threadpoolctl import threadpool_limits
        _limits = threadpool_limits(limits=1)
    except Exception:
        _limits = None
    out = {"implementation": "python3+numpy (single thread); a C++ control plane is expected to be 10-50x faster",
           "budget_us_per_layer": 200.0}
    for K in Ks:
        X = rng.standard_normal((K, H)).astype(np.float32)
        ops = {"router_gemv": [], "topk": [], "dedup": [], "markov_lookup": [], "cache_lookup": [], "total": []}
        for it in range(iters + 200):
            t0 = _t.perf_counter_ns()
            logits = X @ W.T
            t1 = _t.perf_counter_ns()
            idx = np.argpartition(logits, -k, axis=1)[:, -k:]
            t2 = _t.perf_counter_ns()
            mask = np.zeros(E, dtype=bool)
            mask[idx.ravel()] = True
            uniq = np.flatnonzero(mask)
            t3 = _t.perf_counter_ns()
            score = Pm[uniq].sum(0)
            pred = np.argpartition(score, -k)[-k:]
            t4 = _t.perf_counter_ns()
            miss = uniq[~resident[uniq]]
            t5 = _t.perf_counter_ns()
            if it >= 200:  # warm-up
                for name, a, b in (("router_gemv", t0, t1), ("topk", t1, t2), ("dedup", t2, t3),
                                   ("markov_lookup", t3, t4), ("cache_lookup", t4, t5), ("total", t0, t5)):
                    ops[name].append((b - a) / 1e3)
        del pred, miss
        row = {name: {"median_us": float(np.median(v)), "p99_us": float(np.percentile(v, 99))} for name, v in ops.items()}
        if torch is not None:
            Xt, Wt = torch.from_numpy(X), torch.from_numpy(W)
            ts = []
            for it in range(iters + 200):
                t0 = _t.perf_counter_ns()
                torch.topk(Xt @ Wt.T, k, dim=-1)
                if it >= 200:
                    ts.append((_t.perf_counter_ns() - t0) / 1e3)
            row["torch_router_plus_topk"] = {"median_us": float(np.median(ts)), "p99_us": float(np.percentile(ts, 99))}
        row["within_budget_p99"] = row["total"]["p99_us"] < 200.0
        out[f"K{K}"] = row
    if torch is not None:
        torch.set_num_threads(torch_threads)
    if _limits is not None:
        _limits.restore_original_limits()
    return out


# --------------------------------------------------------------------------------------------------
# Analysis driver
# --------------------------------------------------------------------------------------------------
def analyse(tr: ma.RoutingTrace, shape: dict | None, quick: bool = False) -> dict:
    E, k = tr.num_experts, tr.top_k
    domains = tr.domains()
    if "calib" not in domains:
        raise ValueError("trace needs a 'calib' domain for held-out analyses")
    calib = tr.select(["calib"])
    evals = [d for d in domains if d != "calib"]
    ev_all = tr.select(evals)
    sets = {d: tr.select([d]) for d in evals}
    sets["all_eval"] = ev_all
    calib_counts = ma.expert_counts(calib.topk_idx, E)
    res: dict = {"domains": {d: {"sequences": len(s.seq_domain), "tokens": s.N} for d, s in sets.items()},
                 "calibration": {"domain": "calib", "tokens": calib.N}}

    # 1) skew + static/dynamic caches -------------------------------------------------------------
    t = time.perf_counter()
    res["skew"], res["static_hotset"], res["caches"] = {}, {}, {}
    for name, s in sets.items():
        sk = ma.skew_metrics(ma.expert_counts(s.topk_idx, E), FRACS)
        res["skew"][name] = sk if name == "all_eval" else {"mean_over_layers": sk["mean_over_layers"]}
        res["static_hotset"][name] = {}
        res["caches"][name] = {}
        for f in FRACS:
            C = ma.capacity_from_fraction(f, E)
            hot = ma.static_hot_sets(calib_counts, C)
            st = ma.simulate_cache(s.topk_idx, E, C, "static", static_sets=hot)
            res["static_hotset"][name][f"cap{int(f*100)}"] = {"capacity_experts": C, "hit_rate": st["hit_rate"],
                                                               **ma.weighted_static_exposure(s, hot)}
            pols = ("lru", "lfu", "opt") if (name == "all_eval" or not quick) else ("lru",)
            res["caches"][name][f"cap{int(f*100)}"] = {
                "capacity_experts": C, "capacity_below_top_k": C < k,
                **{p: ma.simulate_cache(s.topk_idx, E, C, p)["hit_rate"] for p in pols}}
    log(f"  skew/caches done ({time.perf_counter()-t:.1f}s)")

    # 2) temporal locality windows, Markov tables, lookahead predictors, prefetch sims -----------------
    t = time.perf_counter()
    res["window_locality"] = ma.window_locality(ev_all, windows=(32, 128, 512), fracs=FRACS)
    res["markov"] = {"table_stats": ma.markov_table_stats(calib),
                     **ma.lookahead_eval(calib, ev_all, distances=(1, 2, 3), m_mults=(1, 2))}
    P1 = ma.markov_probs(ma.markov_counts(calib.topk_idx, E, 1))
    mk = np.full((ev_all.L, ev_all.N, k), -1, dtype=np.int64)
    mk[1:] = ma.markov_predict(P1, ev_all.topk_idx, k)
    prefetch = {"markov": mk}
    if ev_all.lookahead_idx is not None and ev_all.lookahead_idx.shape[-1] >= k:
        rl = np.full((ev_all.L, ev_all.N, k), -1, dtype=np.int64)
        rl[1:] = ev_all.lookahead_idx[0, :-1, :, :k]
        prefetch["router"] = rl
    res["prefetch_sim"] = {}
    for f in FRACS:
        C = ma.capacity_from_fraction(f, E)
        row = {"lru": ma.simulate_cache(ev_all.topk_idx, E, C, "lru")}
        for name, pf in prefetch.items():
            row[f"lru+{name}_d1"] = ma.simulate_cache(ev_all.topk_idx, E, C, "lru", prefetch=pf)
        res["prefetch_sim"][f"cap{int(f*100)}"] = row
    log(f"  markov/prefetch done ({time.perf_counter()-t:.1f}s)")

    # 3) multi-token dedup + speculative batching co-simulation ----------------------------------------
    t = time.perf_counter()
    res["dedup"] = {name: ma.dedup_stats(s, Ks=(1, 2, 4, 8, 16)) for name, s in sets.items()}
    res["spec_batch"] = ma.spec_batch_cache_sim(ev_all, Ks=(1, 2, 4, 8), fracs=(0.0,) + FRACS)
    log(f"  dedup/spec-batch done ({time.perf_counter()-t:.1f}s)")

    # 4) I/O roofline (fetch volume -> tokens/s ceiling at a given NVMe bandwidth) ---------------------
    if shape:
        eb = ma.expert_bytes(shape["hidden_size"], shape["expert_intermediate_size"])
        res["expert_bytes_4k_aligned"] = eb
        res["io_roofline_int2"] = {key: {**v, **ma.io_roofline(v["fetches_per_token"], eb["int2_iq2xxs"])}
                                   for key, v in res["spec_batch"].items() if v["K"] in (1, 4)}
    # 5) quality sanity (teacher-forced perplexity) ----------------------------------------------------
    if tr.nll is not None:
        res["perplexity"] = {}
        for name, s in sets.items():
            v = s.nll[~np.isnan(s.nll)]
            if v.size:
                res["perplexity"][name] = float(math.exp(v.mean()))
    return res


def gate1_assessment(res: dict, k: int) -> dict:
    """Explicit, conservative pass/fail rules (thresholds are proposals; edit with care)."""
    st20 = res["static_hotset"]["all_eval"]["cap20"]["hit_rate"]
    lru20 = res["caches"]["all_eval"]["cap20"]["lru"]
    d4 = res["dedup"]["all_eval"].get("K4", {})
    mk = res["markov"]["predictors"].get(f"d1_m{k}", {})
    out = {
        "static_hot20_hit_rate": st20, "lru20_hit_rate": lru20,
        "criterion_static_skew": "held-out static hot set @20% capacity >= 0.40 (2x uniform)",
        "static_skew_pass": st20 >= 0.40,
        "criterion_dynamic_locality": "LRU @20% capacity >= 0.40",
        "dynamic_locality_pass": lru20 >= 0.40,
        "K4_savings_vs_independent_reads": d4.get("savings_vs_independent_reads"),
        "K4_temporal_locality_gain": d4.get("temporal_locality_gain"),
        "criterion_dedup": "K=4 savings >= 0.10 and beyond-chance locality gain > 0.05",
        "dedup_pass": bool(d4) and d4["savings_vs_independent_reads"] >= 0.10 and d4["temporal_locality_gain"] > 0.05,
        "markov_d1_recall_at_k": mk.get("markov_recall"), "freq_d1_recall_at_k": mk.get("freq_recall"),
    }
    out["gate1_pass"] = bool((out["static_skew_pass"] or out["dynamic_locality_pass"]) and out["dedup_pass"])
    return out


def print_summary(model: str, res: dict, extra: dict) -> None:
    def f(x):
        return "n/a" if x is None else f"{x:.3f}"
    print("\n" + "=" * 78)
    print(f"SPLICE Phase 1 summary - {model}")
    print("=" * 78)
    if "perplexity" in res:
        print("perplexity: " + ", ".join(f"{d}={v:.2f}" for d, v in res["perplexity"].items()))
    sk = res["skew"]["all_eval"]["mean_over_layers"]
    print(f"skew (mean over layers): zipf_s={sk['zipf_s']:.2f} gini={sk['gini']:.3f} norm_entropy={sk['norm_entropy']:.3f}")
    print(f"{'capacity':>9} {'in-sample':>9} {'static(ho)':>10} {'LRU':>6} {'LFU':>6} {'OPT':>6}")
    for fr in FRACS:
        key = f"cap{int(fr*100)}"
        c = res["caches"]["all_eval"][key]
        print(f"{key:>9} {sk[f'coverage@{int(fr*100)}']:9.3f} {res['static_hotset']['all_eval'][key]['hit_rate']:10.3f} "
              f"{c['lru']:6.3f} {c['lfu']:6.3f} {c['opt']:6.3f}")
    k = extra.get("top_k", 1)
    print("dedup R=unique/requested (all_eval; uniform-random baseline in brackets): " + ", ".join(
        f"K={key[1:]}: {v['R_dedup']:.3f} [{v['baseline_uniform_unique'] / (int(key[1:]) * k):.3f}]"
        for key, v in res["dedup"]["all_eval"].items()))
    for key, v in res["markov"]["predictors"].items():
        print(f"lookahead {key}: markov={f(v.get('markov_recall'))} freq={f(v.get('freq_recall'))} "
              f"router={f(v.get('router_recall'))} random={f(v.get('random_recall'))}")
    for key, v in res["spec_batch"].items():
        if v["K"] in (1, 4):
            print(f"spec-batch {key}: fetches/tok={v['fetches_per_token']:.2f} rounds/tok={v['io_rounds_per_token']:.2f} "
                  f"misses/round={v['misses_per_round']:.2f}")
    if "cpu_control_plane" in extra:
        for K in (1, 4, 8):
            r = extra["cpu_control_plane"].get(f"K{K}")
            if r:
                print(f"control plane K={K}: total median {r['total']['median_us']:.1f} us, p99 {r['total']['p99_us']:.1f} us per layer")
    if "acceptance" in extra:
        a = extra["acceptance"]
        print(f"draft agreement alpha={a['alpha_top1_agreement']:.3f}; tokens/step K=4: {a['K4']['tokens_per_step_empirical']:.2f}")
    print(f"GATE 1: {extra.get('gate1', {}).get('gate1_pass')}")
    print("=" * 78 + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="short name from fetch_assets.MODELS, HF repo id, or local dir")
    ap.add_argument("--dry-run", action="store_true", help="synthetic trace; exercises the whole pipeline in seconds")
    ap.add_argument("--trace-in", help="analyse an existing trace .npz instead of collecting")
    ap.add_argument("--expert-shape", default=None, help="with --trace-in: 'hidden,expert_intermediate' for I/O roofline")
    ap.add_argument("--calib-tokens", type=int, default=16384)
    ap.add_argument("--eval-tokens", type=int, default=8192, help="tokens per evaluation domain")
    ap.add_argument("--domains", nargs="*", default=list(EVAL_DOMAINS))
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch-seqs", type=int, default=16)
    ap.add_argument("--max-batches", type=int, default=None, help="bounded smoke test: stop after N forward batches")
    ap.add_argument("--lookahead", type=int, default=3)
    ap.add_argument("--no-logits", action="store_true", help="skip lm_head (no perplexity / draft agreement)")
    ap.add_argument("--draft-model", default=None, help="dense draft model sharing the tokenizer (acceptance proxy)")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32",
                    help="target weight/activation dtype (RMSNorm and routing stay FP32)")
    ap.add_argument("--quick", action="store_true", help="fewer cache policies per domain")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args(argv)

    t_all = time.perf_counter()
    extra: dict = {}
    gate_w0, shape, info = None, None, {}
    if args.trace_in:
        tr = ma.RoutingTrace.load(Path(args.trace_in))
        model_name = tr.model
        if args.expert_shape:
            hdim, idim = (int(x) for x in args.expert_shape.split(","))
            shape = {"hidden_size": hdim, "expert_intermediate_size": idim}
        info = {"revision": tr.meta.get("revision"), "arch": tr.arch,
                "shape": {**(shape or {}), "num_experts": tr.num_experts, "top_k": tr.top_k, "moe_layers": tr.L},
                "collection": {k: v for k, v in tr.meta.items() if k not in ("config_notes",)}}
        info["collection"]["tokens"] = tr.N
    elif args.dry_run:
        model_name = "synthetic"
        tr = ma.synthetic_trace(L=8, E=60, k=4, n_seq=16, seq_len=128, seed=0,
                                domains=("calib", "calib", "wikitext2", "gsm8k"))
        shape = {"hidden_size": 2048, "expert_intermediate_size": 1408}
        log(f"dry-run: synthetic trace L={tr.L} E={tr.num_experts} k={tr.top_k} N={tr.N}")
    else:
        if not args.model:
            ap.error("--model or --dry-run required")
        import moe_trace
        model_name = args.model
        doms = {"calib": args.calib_tokens, **{d: args.eval_tokens for d in args.domains}}
        try:
            tr, info = moe_trace.collect(args.model, doms, args.seq_len, args.batch_seqs, args.lookahead,
                                         not args.no_logits, args.max_batches, args.threads, args.dtype)
        except Exception as e:  # never fail silently: record the failure as telemetry
            import traceback
            traceback.print_exc()
            out = write_summary("phase1_moe_locality", {"model": {"name": args.model}, "status": "failed",
                                                        "error": f"{type(e).__name__}: {e}"},
                                sources=[Path(__file__), HERE / "moe_trace.py", HERE / "moe_analysis.py"], tag="FAILED")
            log(f"FAILED; status written to {out}")
            return 1
        gate_w0 = info.pop("gate_weights")[0]
        tokenizer = info.pop("tokenizer")
        shape = info["shape"]
        log(f"collection: {info['collection']['tokens']} tokens in {info['collection']['wall_s']:.0f}s "
            f"({info['collection']['tokens_per_s']:.1f} tok/s); router reconstruction agreement "
            f"{info['collection']['router_reconstruction_agreement']:.4f}")
    if args.trace_in:
        trace_path = Path(args.trace_in)
    else:
        trace_path = run_dir("traces") / f"{model_name.replace('/', '_').replace(':', '_')}_{utc_stamp()}.npz"
        tr.save(trace_path)
        log(f"trace -> {trace_path} ({trace_path.stat().st_size/1e6:.1f} MB)")

    if "calib" not in tr.domains():
        log("ERROR: no calibration sequences in trace (did --max-batches stop before the calib split?)")
        return 2
    if len(tr.domains()) < 2:
        log("ERROR: need at least one evaluation domain besides 'calib' (increase --max-batches)")
        return 2

    log("analysing ...")
    res = analyse(tr, shape, quick=args.quick)

    P1 = ma.markov_probs(ma.markov_counts(tr.select(["calib"]).topk_idx, tr.num_experts, 1))
    H = shape["hidden_size"] if shape else 2048
    extra["cpu_control_plane"] = cpu_control_plane_bench(gate_w0, P1[0] if len(P1) else None, tr.num_experts, tr.top_k, H)

    if args.draft_model and tr.target_top1 is not None and not args.dry_run:
        import moe_trace
        ev = [i for i, d in enumerate(tr.seq_domain) if d != "calib"]
        T = int(tr.seq_offsets[1] - tr.seq_offsets[0])
        ids = info["seqs"][ev] if "seqs" in info else None
        if ids is None:
            log("draft: input ids unavailable; skipping")
        else:
            d = moe_trace.draft_top1(args.draft_model, ids, tokenizer, threads=args.threads)
            tgt = np.concatenate([tr.target_top1[tr.seq_offsets[i]:tr.seq_offsets[i + 1]] for i in ev])
            offs = np.arange(0, len(ev) * T + 1, T)
            extra["acceptance"] = {"draft_model": args.draft_model, "draft_revision": d["revision"],
                                   "vocab_mismatch_tokens": d["vocab_mismatch_tokens"], "vocab_checked": d["vocab_checked"],
                                   "draft_wall_s": d["wall_s"], **ma.acceptance_stats(tgt, d["top1"], offs)}
    extra["gate1"] = gate1_assessment(res, tr.top_k)
    extra["top_k"] = tr.top_k
    info.pop("seqs", None)

    payload = {
        "status": "ok" if not args.dry_run else "dry-run (synthetic trace; NOT model data)",
        "model": {"name": model_name, **({k: v for k, v in info.items() if k in ("revision", "arch", "shape")})},
        "collection": info.get("collection"),
        "trace_file": str(trace_path.name),
        "results": res, **extra,
        "timing": {"total_wall_s": time.perf_counter() - t_all}, "memory": {"peak_rss_bytes": peak_rss_bytes()},
        "args": vars(args),
    }
    out = write_summary("phase1_moe_locality", payload,
                        sources=[Path(__file__), HERE / "moe_trace.py", HERE / "moe_analysis.py"],
                        tag=("dryrun" if args.dry_run else model_name.replace("/", "_")) + (f"_{args.tag}" if args.tag else ""))
    print_summary(model_name, res, extra)
    log(f"summary -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
