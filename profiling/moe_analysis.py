"""Routing-trace analysis for SPLICE Phase 1 (pure numpy; no torch dependency).

A *routing trace* records, for every MoE layer ``l`` and token ``t``, the ``k`` routed experts the
model selected (shared experts are excluded: they are always resident in Tier 0).  Everything the
SPLICE control plane cares about can be derived from it:

* activation skew / hot-set coverage            -> Tier-1 sizing (10/20/30 % of routed experts)
* online cache policies (LRU, LFU, Belady OPT)  -> ablation 1 (naive streaming vs. Tier-1 cache)
* cross-layer Markov tables P(E_{l+d} | E_l)    -> ablation 2 (LRU vs. LRU + Markov lookahead)
* K-token expert de-duplication                 -> ablation 3 (single-token vs. speculative K-token)

Conventions: hit rates and ratios are fractions in [0, 1]; ``L`` = number of MoE layers,
``E`` = routed experts per layer, ``k`` = experts per token, ``N`` = tokens.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

# --------------------------------------------------------------------------------------------------
# Trace container
# --------------------------------------------------------------------------------------------------


@dataclass
class RoutingTrace:
    model: str
    arch: str
    num_experts: int
    top_k: int
    moe_layers: list[int]                 # decoder-layer index of each MoE layer
    topk_idx: np.ndarray                  # [L, N, k] int16 expert ids (unordered within a token)
    seq_offsets: np.ndarray               # [S+1] int64 token offsets of the sequences
    seq_domain: list[str]                 # [S] corpus/domain name of each sequence
    topk_w: np.ndarray | None = None      # [L, N, k] float32 routing weights actually applied
    lookahead_idx: np.ndarray | None = None  # [D, L, N, m] top-m router-lookahead predictions for layer l+d
    target_top1: np.ndarray | None = None    # [N] int32 argmax next-token prediction of the target model
    nll: np.ndarray | None = None            # [N] float32 NLL of the true next token (nan at sequence ends)
    meta: dict = field(default_factory=dict)

    @property
    def L(self) -> int:
        return int(self.topk_idx.shape[0])

    @property
    def N(self) -> int:
        return int(self.topk_idx.shape[1])

    def domains(self) -> list[str]:
        return sorted(set(self.seq_domain))

    def select(self, domains: Iterable[str]) -> "RoutingTrace":
        """Sub-trace containing only sequences whose domain is in ``domains`` (order preserved)."""
        domains = set(domains)
        keep = [i for i, d in enumerate(self.seq_domain) if d in domains]
        if not keep:
            raise ValueError(f"no sequences for domains {sorted(domains)}")
        tok = np.concatenate([np.arange(self.seq_offsets[i], self.seq_offsets[i + 1]) for i in keep])
        lens = np.array([self.seq_offsets[i + 1] - self.seq_offsets[i] for i in keep])
        offs = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)

        def take(a, axis):
            return None if a is None else np.take(a, tok, axis=axis)

        return RoutingTrace(self.model, self.arch, self.num_experts, self.top_k, list(self.moe_layers),
                            take(self.topk_idx, 1), offs, [self.seq_domain[i] for i in keep],
                            take(self.topk_w, 1), take(self.lookahead_idx, 2), take(self.target_top1, 0),
                            take(self.nll, 0), dict(self.meta))

    @staticmethod
    def concat(traces: list["RoutingTrace"], model: str | None = None) -> "RoutingTrace":
        """Merge traces of the same model (routing is computed per sequence, so merging is exact)."""
        t0 = traces[0]
        for t in traces[1:]:
            if (t.num_experts, t.top_k, t.moe_layers) != (t0.num_experts, t0.top_k, t0.moe_layers):
                raise ValueError("traces come from different model shapes")
        lens = np.concatenate([np.diff(t.seq_offsets) for t in traces])
        offs = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)

        def cat(name, axis):
            vals = [getattr(t, name) for t in traces]
            if any(v is None for v in vals):
                return None
            if name == "lookahead_idx" and len({v.shape[0] for v in vals} | {v.shape[-1] for v in vals}) > 2:
                return None
            return np.concatenate(vals, axis=axis)

        return RoutingTrace(model or t0.model, t0.arch, t0.num_experts, t0.top_k, list(t0.moe_layers),
                            np.concatenate([t.topk_idx for t in traces], axis=1), offs,
                            sum((list(t.seq_domain) for t in traces), []), cat("topk_w", 1), cat("lookahead_idx", 2),
                            cat("target_top1", 0), cat("nll", 0), {"merged_from": [t.meta for t in traces]})

    def save(self, path: Path) -> None:
        arrays = {"topk_idx": self.topk_idx, "seq_offsets": self.seq_offsets}
        for name in ("topk_w", "lookahead_idx", "target_top1", "nll"):
            v = getattr(self, name)
            if v is not None:
                arrays[name] = v
        header = {"model": self.model, "arch": self.arch, "num_experts": self.num_experts, "top_k": self.top_k,
                  "moe_layers": self.moe_layers, "seq_domain": self.seq_domain, "meta": self.meta}
        np.savez_compressed(path, header=np.frombuffer(json.dumps(header).encode(), dtype=np.uint8), **arrays)

    @staticmethod
    def load(path: Path) -> "RoutingTrace":
        z = np.load(path, allow_pickle=False)
        h = json.loads(bytes(z["header"]).decode())
        get = lambda n: z[n] if n in z.files else None  # noqa: E731
        return RoutingTrace(h["model"], h["arch"], h["num_experts"], h["top_k"], h["moe_layers"], z["topk_idx"],
                            z["seq_offsets"], h["seq_domain"], get("topk_w"), get("lookahead_idx"),
                            get("target_top1"), get("nll"), h.get("meta", {}))


# --------------------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------------------

def multi_hot(idx_lnk: np.ndarray, E: int) -> np.ndarray:
    """[L, N, k] expert ids -> [L, N, E] bool membership."""
    L, N, k = idx_lnk.shape
    out = np.zeros((L, N, E), dtype=bool)
    li = np.arange(L)[:, None, None]
    ti = np.arange(N)[None, :, None]
    out[li, ti, idx_lnk.astype(np.int64)] = True
    return out


def capacity_from_fraction(frac: float, E: int) -> int:
    return int(round(frac * E))


def _pct(a: np.ndarray, qs=(10, 50, 90)) -> dict:
    a = np.asarray(a, dtype=np.float64)
    return {f"p{q}": float(np.percentile(a, q)) for q in qs} if a.size else {}


def expert_counts(idx_lnk: np.ndarray, E: int) -> np.ndarray:
    L = idx_lnk.shape[0]
    return np.stack([np.bincount(idx_lnk[l].ravel().astype(np.int64), minlength=E) for l in range(L)])


# --------------------------------------------------------------------------------------------------
# 1. Activation skew / power law
# --------------------------------------------------------------------------------------------------

def gini(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, dtype=np.float64))
    n = x.size
    if n == 0 or x.sum() == 0:
        return 0.0
    cum = np.cumsum(x)
    return float((n + 1 - 2 * (cum.sum() / cum[-1])) / n)


def zipf_exponent(counts: np.ndarray) -> float:
    """Least-squares slope s of log(freq) = c - s*log(rank) over non-zero ranks."""
    c = np.sort(np.asarray(counts, dtype=np.float64))[::-1]
    c = c[c > 0]
    if c.size < 3:
        return float("nan")
    r = np.arange(1, c.size + 1)
    s, _ = np.polyfit(np.log(r), np.log(c), 1)
    return float(-s)


def skew_metrics(counts_le: np.ndarray, fracs=(0.1, 0.2, 0.3)) -> dict:
    """Per-layer popularity skew of routed experts. ``coverage@f`` = share of activations captured
    by the top-f fraction of experts *of the same data* (in-sample oracle static cache)."""
    L, E = counts_le.shape
    per_layer = []
    for l in range(L):
        c = counts_le[l].astype(np.float64)
        tot = c.sum()
        srt = np.sort(c)[::-1]
        p = c / tot if tot else c
        nz = p[p > 0]
        ent = float(-(nz * np.log(nz)).sum() / math.log(E)) if nz.size else 0.0
        row = {f"coverage@{int(f*100)}": float(srt[:capacity_from_fraction(f, E)].sum() / tot) if tot else 0.0
               for f in fracs}
        row.update({"zipf_s": zipf_exponent(c), "gini": gini(c), "norm_entropy": ent,
                    "max_over_mean": float(srt[0] / c.mean()) if tot else 0.0,
                    "dead_experts": int((c == 0).sum())})
        per_layer.append(row)
    agg = {key: float(np.mean([r[key] for r in per_layer])) for key in per_layer[0]}
    agg["uniform_coverage_baseline"] = {f"coverage@{int(f*100)}": capacity_from_fraction(f, E) / E for f in fracs}
    return {"mean_over_layers": agg, "per_layer": per_layer}


def window_locality(tr: RoutingTrace, windows=(32, 128, 512), fracs=(0.1, 0.2, 0.3)) -> dict:
    """Temporal locality: coverage of the top-f experts *chosen inside each window of W consecutive
    tokens* (per sequence, per layer).  Compare with global coverage@f: the gap is the locality that a
    dynamic (LRU-like) Tier-1 cache can exploit but a static hot set cannot."""
    E = tr.num_experts
    out = {}
    for W in windows:
        res = {f"coverage@{int(f*100)}": [] for f in fracs}
        distinct = []
        for s in range(len(tr.seq_domain)):
            a, b = tr.seq_offsets[s], tr.seq_offsets[s + 1]
            for w0 in range(a, b - W + 1, W):
                cnt = expert_counts(tr.topk_idx[:, w0:w0 + W], E)
                srt = -np.sort(-cnt, axis=1)
                tot = cnt.sum(1)
                distinct.append(float((cnt > 0).sum(1).mean()))
                for f in fracs:
                    res[f"coverage@{int(f*100)}"].append(float(np.mean(srt[:, :capacity_from_fraction(f, E)].sum(1) / tot)))
        out[f"W{W}"] = {k: (float(np.mean(v)) if v else None) for k, v in res.items()}
        # working set: distinct experts a layer touches inside the window (E = all experts)
        out[f"W{W}"]["distinct_experts_per_layer"] = float(np.mean(distinct)) if distinct else None
        out[f"W{W}"]["distinct_fraction_of_E"] = (float(np.mean(distinct)) / E) if distinct else None
    return out


# --------------------------------------------------------------------------------------------------
# 2. Cache simulation (per-layer caches, vectorised over layers, token-granular accesses)
# --------------------------------------------------------------------------------------------------

def _evict_to_capacity(in_cache: np.ndarray, keep_key: np.ndarray, C: int) -> int:
    """Evict lowest ``keep_key`` entries per layer until each layer holds <= C experts."""
    over = in_cache.sum(1) - C
    if (over <= 0).all():
        return 0
    L = in_cache.shape[0]
    key = np.where(in_cache, keep_key, np.inf)
    mo = int(over.max())
    cand = np.argpartition(key, mo - 1, axis=1)[:, :mo] if mo < key.shape[1] else np.argsort(key, axis=1)[:, :mo]
    # argpartition does not order the first mo; order them by key so we evict the lowest first
    ck = np.take_along_axis(key, cand, 1)
    cand = np.take_along_axis(cand, np.argsort(ck, axis=1, kind="stable"), 1)
    sel = np.arange(mo)[None, :] < over[:, None]
    rows = np.broadcast_to(np.arange(L)[:, None], cand.shape)[sel]
    in_cache[rows, cand[sel]] = False
    return int(sel.sum())


def next_use_times(idx_lnk: np.ndarray, E: int) -> np.ndarray:
    """For each (l, t, j): index of the next token > t that uses the same expert at layer l (or N+big)."""
    L, N, k = idx_lnk.shape
    INF = np.iinfo(np.int64).max // 4
    nxt = np.full((L, N, k), INF, dtype=np.int64)
    last = np.full((L, E), INF, dtype=np.int64)
    li = np.arange(L)[:, None]
    for t in range(N - 1, -1, -1):
        ids = idx_lnk[:, t, :].astype(np.int64)
        nxt[:, t, :] = last[li, ids]
        last[li, ids] = t
    return nxt


def simulate_cache(idx_lnk: np.ndarray, E: int, C: int, policy: str = "lru",
                   static_sets: np.ndarray | None = None, prefetch: np.ndarray | None = None,
                   token_hits: np.ndarray | None = None) -> dict:
    """Online per-layer expert cache of capacity C experts.

    policy: 'lru' | 'lfu' | 'opt' (Belady) | 'static' (fixed hot set ``static_sets`` [L, E] bool).
    prefetch: optional [L, N, m] expert ids inserted into layer l's cache *before* token t's access
      (predictions made at layer l-1 of the same token). Prefetches count as fetches when not resident.
    Returns hits/accesses plus fetch accounting (demand misses + prefetch fetches)."""
    L, N, k = idx_lnk.shape
    li = np.arange(L)[:, None]
    acc = L * N * k
    if policy == "static":
        assert static_sets is not None
        hm = static_sets[li[:, :, None], idx_lnk.astype(np.int64)]
        if token_hits is not None:
            token_hits[:] = hm.sum(axis=(0, 2))
        hits = int(hm.sum())
        return {"policy": "static", "capacity": C, "hit_rate": hits / acc, "accesses": acc,
                "demand_misses": acc - hits, "prefetch_fetches": 0, "useful_prefetches": 0}
    in_cache = np.zeros((L, E), dtype=bool)
    key = np.zeros((L, E), dtype=np.float64)     # higher = keep
    freq = np.zeros((L, E), dtype=np.float64)
    nxt_all = next_use_times(idx_lnk, E) if policy == "opt" else None
    hits = pf_fetch = pf_useful = 0
    pf_mark = np.zeros((L, E), dtype=bool)
    for t in range(N):
        ids = idx_lnk[:, t, :].astype(np.int64)
        if prefetch is not None and C > 0:
            p = prefetch[:, t, :].astype(np.int64)
            valid = p >= 0
            pr, pc = np.broadcast_to(li, p.shape)[valid], p[valid]
            new = ~in_cache[pr, pc]
            pf_fetch += int(new.sum())
            pf_mark[pr[new], pc[new]] = True
            in_cache[pr, pc] = True
            if policy == "lru":
                key[pr, pc] = np.maximum(key[pr, pc], t - 0.5)
            elif policy == "lfu":
                key[pr, pc] = np.maximum(key[pr, pc], freq[pr, pc] + (t - 0.5) / (N + 1))
            _evict_to_capacity(in_cache, key, C)
        h = in_cache[li, ids]
        hits += int(h.sum())
        if token_hits is not None:
            token_hits[t] = int(h.sum())
        pf_useful += int((h & pf_mark[li, ids]).sum())
        pf_mark[li, ids] = False
        if C == 0:
            continue
        in_cache[li, ids] = True
        if policy == "lru":
            key[li, ids] = t
        elif policy == "lfu":
            freq[li, ids] += 1
            key[li, ids] = freq[li, ids] + t / (N + 1)
        elif policy == "opt":
            key[li, ids] = -nxt_all[:, t, :].astype(np.float64)
        else:
            raise ValueError(policy)
        _evict_to_capacity(in_cache, key, C)
        pf_mark &= in_cache
    return {"policy": policy + ("+prefetch" if prefetch is not None else ""), "capacity": C,
            "hit_rate": hits / acc, "accesses": acc, "demand_misses": acc - hits,
            "prefetch_fetches": pf_fetch, "useful_prefetches": pf_useful,
            "fetches_per_token": (acc - hits + pf_fetch) / N, "demand_misses_per_token": (acc - hits) / N}


def static_hot_sets(calib_counts_le: np.ndarray, C: int) -> np.ndarray:
    L, E = calib_counts_le.shape
    sets = np.zeros((L, E), dtype=bool)
    top = np.argsort(-calib_counts_le, axis=1, kind="stable")[:, :C]
    sets[np.arange(L)[:, None], top] = True
    return sets


def weighted_static_exposure(tr: RoutingTrace, sets: np.ndarray) -> dict:
    """Share of routed-expert work (by count and by routing weight) served by the static hot set.
    With tiered precision (Tier 1 INT4 / Tier 2 INT2) the complement is the *INT2 exposure*."""
    li = np.arange(tr.L)[:, None, None]
    inset = sets[li, tr.topk_idx.astype(np.int64)]
    res = {"hot_share_by_count": float(inset.mean())}
    if tr.topk_w is not None:
        w = tr.topk_w.astype(np.float64)
        res["hot_share_by_weight"] = float((w * inset).sum() / w.sum())
    res["int2_exposure_by_count"] = 1 - res["hot_share_by_count"]
    if "hot_share_by_weight" in res:
        res["int2_exposure_by_weight"] = 1 - res["hot_share_by_weight"]
    return res


# --------------------------------------------------------------------------------------------------
# 3. Cross-layer Markov transition tables
# --------------------------------------------------------------------------------------------------

def markov_counts(idx_lnk: np.ndarray, E: int, d: int = 1) -> np.ndarray:
    """C[l, i, j] = #tokens with expert i at MoE layer l and expert j at layer l+d.  Shape [L-d, E, E]."""
    L = idx_lnk.shape[0]
    A = multi_hot(idx_lnk, E).astype(np.float32)
    return np.stack([A[l].T @ A[l + d] for l in range(L - d)]).astype(np.int64)


def markov_probs(counts_lee: np.ndarray, alpha: float = 0.0) -> np.ndarray:
    """P[l, i, j] = P(E_{l+d} = j | E_l = i) (row-normalised by the number of tokens that chose i)."""
    rows = counts_lee.sum(-1, keepdims=True).astype(np.float64)
    E = counts_lee.shape[-1]
    return (counts_lee + alpha) / np.maximum(rows + alpha * E, 1e-12)


def _recall_precision(pred_lnm: np.ndarray, truth_lnk: np.ndarray, E: int) -> tuple[float, float]:
    L, N, m = pred_lnm.shape
    T = multi_hot(truth_lnk, E)
    li = np.arange(L)[:, None, None]
    ti = np.arange(N)[None, :, None]
    valid = pred_lnm >= 0
    hit = T[li, ti, np.where(valid, pred_lnm, 0).astype(np.int64)] & valid
    k = truth_lnk.shape[-1]
    return float(hit.sum() / (L * N * k)), float(hit.sum() / max(valid.sum(), 1))


def topm(scores: np.ndarray, m: int) -> np.ndarray:
    return np.argsort(-scores, axis=-1, kind="stable")[..., :m]


def markov_predict(P_lee: np.ndarray, idx_src_lnk: np.ndarray, m: int) -> np.ndarray:
    """Score_j = sum_{i in S_l} P(j | i); returns top-m predictions [L-d, N, m]."""
    Ld, E, _ = P_lee.shape
    A = multi_hot(idx_src_lnk[:Ld], E).astype(np.float32)
    scores = np.einsum("lne,lej->lnj", A, P_lee.astype(np.float32))
    return topm(scores, m)


def mutual_information(counts_lee: np.ndarray) -> dict:
    mi, hy = [], []
    for C in counts_lee.astype(np.float64):
        p = C / C.sum()
        px, py = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
        nz = p > 0
        mi.append(float((p[nz] * np.log(p[nz] / (px @ py)[nz])).sum()))
        q = py[py > 0]
        hy.append(float(-(q * np.log(q)).sum()))
    return {"mi_nats_mean": float(np.mean(mi)), "h_next_nats_mean": float(np.mean(hy)),
            "mi_over_h_next": float(np.mean(np.array(mi) / np.array(hy)))}


def lookahead_eval(calib: RoutingTrace, ev: RoutingTrace, distances=(1, 2, 3), m_mults=(1, 2)) -> dict:
    """Recall/precision of predictors for the experts of MoE layer l+d made at layer l:
       markov  : empirical P(E_{l+d}|E_l) from the calibration split (zero-cost table lookup)
       freq    : static popularity of layer l+d (calibration) — the no-information baseline
       router  : router lookahead, gate_{l+d}(RMSNorm_{l+d}(h_l)) using the model's own (untrained) router
       random  : m / E
    """
    E, k = ev.num_experts, ev.top_k
    out = {}
    calib_counts = expert_counts(calib.topk_idx, E)
    for d in distances:
        if d >= ev.L:
            continue
        P = markov_probs(markov_counts(calib.topk_idx, E, d), alpha=0.0)
        truth = ev.topk_idx[d:]
        for mm in m_mults:
            m = k * mm
            r_mk, p_mk = _recall_precision(markov_predict(P, ev.topk_idx, m), truth, E)
            fp = topm(calib_counts[d:].astype(np.float64), m)[:, None, :].repeat(ev.N, 1)
            r_fq, p_fq = _recall_precision(fp, truth, E)
            row = {"markov_recall": r_mk, "markov_precision": p_mk, "freq_recall": r_fq, "freq_precision": p_fq,
                   "random_recall": m / E}
            if ev.lookahead_idx is not None and ev.lookahead_idx.shape[0] >= d and ev.lookahead_idx.shape[-1] >= m:
                pred = ev.lookahead_idx[d - 1, :ev.L - d, :, :m].astype(np.int64)
                r_rt, p_rt = _recall_precision(pred, truth, E)
                row.update({"router_recall": r_rt, "router_precision": p_rt})
            out[f"d{d}_m{m}"] = row
    mi = mutual_information(markov_counts(ev.topk_idx, E, 1))
    return {"predictors": out, "information": mi}


def markov_table_stats(calib: RoutingTrace) -> dict:
    E = calib.num_experts
    C = markov_counts(calib.topk_idx, E, 1)
    P = markov_probs(C)
    row_max = P.max(-1)
    used = C.sum(-1) > 0
    return {"tables": int(C.shape[0]), "entries": int(C.size), "nonzero_fraction": float((C > 0).mean()),
            "mean_top1_transition_prob": float(row_max[used].mean()),
            "bytes_fp16": int(C.size * 2), "bytes_uint8_quantised": int(C.size)}


# --------------------------------------------------------------------------------------------------
# 4. Multi-token (speculative window) expert de-duplication
# --------------------------------------------------------------------------------------------------

def window_unions(tr: RoutingTrace, K: int) -> np.ndarray:
    """[W, L] number of unique experts per non-overlapping window of K tokens (within sequences)."""
    E = tr.num_experts
    res = []
    for s in range(len(tr.seq_domain)):
        a, b = int(tr.seq_offsets[s]), int(tr.seq_offsets[s + 1])
        n = (b - a) // K
        if n == 0:
            continue
        A = multi_hot(tr.topk_idx[:, a:a + n * K], E)  # [L, nK, E]
        U = A.reshape(tr.L, n, K, E).any(2).sum(-1)    # [L, n]
        res.append(U.T)
    return np.concatenate(res, 0) if res else np.zeros((0, tr.L), dtype=np.int64)


def dedup_stats(tr: RoutingTrace, Ks=(1, 2, 4, 8, 16)) -> dict:
    E, k = tr.num_experts, tr.top_k
    counts = expert_counts(tr.topk_idx, E).astype(np.float64)
    p_incl = counts / tr.N                       # [L, E] marginal inclusion probability per token
    out = {}
    for K in Ks:
        U = window_unions(tr, K)
        if U.size == 0:
            continue
        uniq = U.mean()
        uni = E * (1 - (1 - k / E) ** K)
        ind = float(np.mean((1 - (1 - p_incl) ** K).sum(1)))
        out[f"K{K}"] = {
            "unique_experts_per_layer": float(uniq),
            "R_dedup": float(uniq / (K * k)),                  # unique / total requested
            "io_amplification_vs_single_token": float(uniq / k),  # experts per verify step vs one token
            "savings_vs_independent_reads": float(1 - uniq / (K * k)),
            "baseline_uniform_unique": float(uni),
            "baseline_independent_marginal_unique": ind,
            "temporal_locality_gain": float(1 - uniq / ind) if ind else 0.0,
            "R_dedup_dist": _pct(U.ravel() / (K * k)),
            "windows": int(U.shape[0]),
            "per_layer_unique": [float(x) for x in U.mean(0)],
        }
    return out


def spec_batch_cache_sim(tr: RoutingTrace, Ks=(1, 2, 4, 8), fracs=(0.0, 0.1, 0.2, 0.3)) -> dict:
    """Co-simulate K-token verification windows with a per-layer LRU Tier-1 cache.

    Per window and layer, the union of the K tokens' experts is needed once; non-resident ones are
    fetched in one batched NVMe round.  Reports fetches/token (bytes), synchronous I/O rounds/token
    (latency stalls) and mean misses per round (achievable queue depth).  K=1 is plain decoding."""
    E, L = tr.num_experts, tr.L
    out = {}
    for f in fracs:
        C = capacity_from_fraction(f, E)
        for K in Ks:
            in_cache = np.zeros((L, E), dtype=bool)
            key = np.zeros((L, E))
            fetch = rounds = ntok = nwin = 0
            w = 0
            for s in range(len(tr.seq_domain)):
                a, b = int(tr.seq_offsets[s]), int(tr.seq_offsets[s + 1])
                n = (b - a) // K
                if n == 0:
                    continue
                A = multi_hot(tr.topk_idx[:, a:a + n * K], E).reshape(L, n, K, E).any(2)  # [L, n, E]
                for j in range(n):
                    U = A[:, j, :]
                    miss = U & ~in_cache
                    mc = miss.sum(1)
                    fetch += int(mc.sum())
                    rounds += int((mc > 0).sum())
                    if C > 0:
                        in_cache |= U
                        key[U] = w
                        _evict_to_capacity(in_cache, key, C)
                    w += 1
                ntok += n * K
                nwin += n
            out[f"cap{int(f*100)}_K{K}"] = {
                "capacity_fraction": f, "capacity_experts": C, "K": K,
                "fetches_per_token": fetch / ntok, "io_rounds_per_token": rounds / ntok,
                "misses_per_round": fetch / max(rounds, 1), "tokens": ntok, "windows": nwin,
            }
    return out


# --------------------------------------------------------------------------------------------------
# 5. Draft/target agreement (speculative acceptance proxy)
# --------------------------------------------------------------------------------------------------

def acceptance_stats(target_top1: np.ndarray, draft_top1: np.ndarray, seq_offsets: np.ndarray,
                     Ks=(1, 2, 4, 5, 8)) -> dict:
    """Greedy speculative decoding accepts draft token i iff it equals the target's argmax given the
    same prefix.  With teacher-forced text we measure top-1 agreement alpha and the empirical number
    of tokens produced per verification step (accepted run + 1 target token) for window K."""
    agree_runs = []
    for s in range(len(seq_offsets) - 1):
        a, b = int(seq_offsets[s]), int(seq_offsets[s + 1]) - 1  # last position has no next token
        agree_runs.append((target_top1[a:b] == draft_top1[a:b]).astype(np.int8))
    alpha = float(np.mean(np.concatenate(agree_runs))) if agree_runs else float("nan")
    res = {"alpha_top1_agreement": alpha}
    for K in Ks:
        prod = []
        for ag in agree_runs:
            n = ag.size
            for t in range(0, n - K + 1, K):
                run = 0
                while run < K and ag[t + run]:
                    run += 1
                prod.append(run + 1)
        iid = (1 - alpha ** (K + 1)) / (1 - alpha) if alpha < 1 else K + 1
        res[f"K{K}"] = {"tokens_per_step_empirical": float(np.mean(prod)) if prod else None,
                        "tokens_per_step_iid_model": float(iid)}
    return res


# --------------------------------------------------------------------------------------------------
# 6. Expert sizes & I/O roofline
# --------------------------------------------------------------------------------------------------

BITS_PER_WEIGHT = {"bf16": 16.0, "int8": 8.5, "int4_q4k": 4.5, "int2_iq2xxs": 2.0625}


def expert_bytes(hidden: int, inter: int, n_mats: int = 3, align: int = 4096) -> dict:
    params = n_mats * hidden * inter
    out = {"params": params}
    for name, bpw in BITS_PER_WEIGHT.items():
        raw = params * bpw / 8
        out[name] = int(math.ceil(raw / align) * align)
    return out


def io_roofline(fetches_per_token: float, bytes_per_expert: int, bw_GBps: Iterable[float] = (2.0, 4.0, 5.0, 7.0)) -> dict:
    bpt = fetches_per_token * bytes_per_expert
    return {"bytes_per_token": bpt,
            **{f"max_tok_s_at_{bw:g}GBps": (bw * 1e9 / bpt if bpt else float("inf")) for bw in bw_GBps}}


# --------------------------------------------------------------------------------------------------
# Synthetic traces (dry-run / tests)
# --------------------------------------------------------------------------------------------------

def synthetic_trace(L=6, E=32, k=4, n_seq=8, seq_len=256, zipf_s=0.8, markov=0.35, sticky=0.25,
                    seed=0, domains=("calib", "eval")) -> RoutingTrace:
    """Zipf popularity + cross-layer Markov preference + token-to-token stickiness."""
    rng = np.random.default_rng(seed)
    pop = []
    for _ in range(L):
        w = 1.0 / np.arange(1, E + 1) ** zipf_s
        pop.append(rng.permutation(w / w.sum()))
    pref = rng.dirichlet(np.full(E, 0.3), size=(L, E))  # pref[l, i] = distribution over layer l+1 experts
    N = n_seq * seq_len
    idx = np.zeros((L, N, k), dtype=np.int16)
    for t in range(N):
        new_seq = t % seq_len == 0
        for l in range(L):
            p = (1 - markov - sticky) * pop[l]
            if l > 0:
                p = p + markov * pref[l - 1][idx[l - 1, t]].mean(0)
            else:
                p = p + markov * pop[l]
            if not new_seq:
                st = np.zeros(E)
                st[idx[l, t - 1]] = 1.0 / k
                p = p + sticky * st
            else:
                p = p + sticky * pop[l]
            p = p / p.sum()
            idx[l, t] = rng.choice(E, size=k, replace=False, p=p)
    offs = np.arange(0, N + 1, seq_len, dtype=np.int64)
    dom = [domains[i % len(domains)] for i in range(n_seq)]
    w = rng.dirichlet(np.ones(k), size=(L, N)).astype(np.float32)
    return RoutingTrace("synthetic", "synthetic", E, k, list(range(L)), idx, offs, dom, topk_w=w,
                        meta={"zipf_s": zipf_s, "markov": markov, "sticky": sticky, "seed": seed})
