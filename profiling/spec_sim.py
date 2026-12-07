"""Stage-1 simulators for SPLICE design v2 (pure numpy; see docs/DESIGN_V2.md §4 and §7).

1. ``simulate_speculative`` — speculative decoding with a per-layer LRU Tier-1 cache, driven by a
   *real* per-position acceptance sequence (draft top-1 == target top-1) instead of assuming every
   draft is accepted.  Window policies:
     * fixed K (K positions = current token + K-1 drafts);
     * ``alpha_ema``: K chosen each window from a running acceptance estimate and a per-K I/O cost table;
     * ``conf_stop``: the drafter stops when the cumulative draft confidence falls below a threshold
       (dynamic draft length, as in prior speculative-decoding work; uses no residency information);
     * ``truncate``: draft Kmax, then *causal window truncation* — at each layer, drop the trailing
       positions whose cumulative draft confidence is below a threshold **if** they would add SSD misses
       at that layer.  Attention is causal, so the kept prefix is verified exactly as before.
   Reports bytes (fetches), synchronous rounds and modelled I/O time per *accepted* token.

2. ``simulate_staged`` — router-lookahead prefetch into a separate FIFO staging ring (prefetches are
   promoted to the demand LRU only on first use, so wrong guesses cannot evict demand-cached experts),
   with rank-based admission (only the top ``m_admit`` lookahead predictions are prefetched).

Conventions follow moe_analysis.py: idx is [L, N, k] expert ids of the evaluation tokens, sequences
are delimited by ``offsets``; capacities are experts per layer.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import moe_analysis as ma

# Phase-2 fit (analysis_io_budget_*.json -> fit): round = t0 + M * B / BW
T0_S = 4.0589632875280557e-4
BW_BPS = 5.173876248800237e9


@dataclass
class IOCost:
    bytes_per_expert: float
    t0_s: float = T0_S
    bw_bps: float = BW_BPS

    def round_s(self, misses: np.ndarray | int) -> float:
        m = np.asarray(misses)
        return float(((m > 0) * self.t0_s + m * self.bytes_per_expert / self.bw_bps).sum())


def acceptance_vector(draft_top1: np.ndarray, target_top1: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """agree[t] = draft's proposal for position t+1 equals the target's argmax at t (False at sequence ends)."""
    ag = draft_top1 == target_top1
    ag[np.asarray(offsets[1:]) - 1] = False
    return ag


def expected_tokens(alpha: float, K: int) -> float:
    """Tokens gained per window of K positions under iid acceptance: 1 + a + ... + a^(K-1)."""
    return float(K) if alpha >= 1 else (1 - alpha ** K) / (1 - alpha)


# --------------------------------------------------------------------------------------------------
# 1. Speculative windows with real acceptance
# --------------------------------------------------------------------------------------------------

def simulate_speculative(A: np.ndarray, offsets: np.ndarray, agree: np.ndarray, C: int, cost: IOCost,
                         policy: str = "fixed", K: int = 4, Kmax: int = 5, conf: np.ndarray | None = None,
                         theta: float = 0.5, cost_table: dict | None = None, alpha0: float = 0.5,
                         ema: float = 0.05, window_overhead_s: float = 0.0, alt: np.ndarray | None = None,
                         min_extra: int = 1, explore_every: int = 16,
                         first_rejected: np.ndarray | None = None) -> dict:
    """A: [L, N, E] bool multi-hot routing of the evaluation tokens.  agree/conf: [N] per position.

    The window starting at token t verifies positions t..t+K-1.  Position i >= 1 holds the draft for
    token t+i, which is correct iff agree[t+i-1]; tokens gained = accepted run + 1 (the target's own
    token).

    Routing of a *rejected* position (a wrong draft token, or any position after one) is unknown: the
    trace only has the routing of the correct token.  ``alt`` chooses the model:
      * None  -> use the correct token's routing (optimistic: those experts are needed again in the next
                 window, so wrong drafts look like free prefetches);
      * array -> alt[j] is a substitute position whose routing stands in for a wrong token at j
                 (e.g. a random position of another sequence in the same domain: pessimistic, no locality).
    Accepted positions always use their own (correct) routing. If provided, ``first_rejected``
    is a bool [L, N, E] array indexed by the rejected token position j (its proposal was emitted
    at j-1). It overrides routing only for the first rejection in each window; later positions
    still use the existing ``alt`` model.

    truncate: at each layer, the tail from the first position whose cumulative draft confidence is below
    ``theta`` is dropped if it would add at least ``min_extra`` SSD misses at that layer.
    alpha_ema: every ``explore_every``-th window drafts at least K = 2 so the acceptance estimate keeps
    learning even while the controller prefers K = 1."""
    L, N, E = A.shape
    if first_rejected is not None and (first_rejected.shape != A.shape or first_rejected.dtype != np.bool_):
        raise ValueError("first_rejected must be a bool array with the same shape as A")
    in_cache = np.zeros((L, E), bool)
    key = np.zeros((L, E))
    tokens = fetch = rounds = windows = 0
    io_s = 0.0
    pos_layers = 0            # verified positions x layers (compute proxy, includes truncated work)
    k_hist = np.zeros(Kmax + 2, np.int64)
    truncations = 0
    alpha_hat = alpha0
    w = 0
    for s in range(len(offsets) - 1):
        a, b = int(offsets[s]), int(offsets[s + 1])
        t = a
        while t < b:
            if policy == "fixed":
                Kc = K
            elif policy == "alpha_ema":
                Kc = max(range(1, Kmax + 1), key=lambda k_: expected_tokens(alpha_hat, k_) /
                         (window_overhead_s + cost_table[k_]))
                if explore_every and w % explore_every == 0:
                    Kc = max(Kc, 2)
            elif policy == "conf_stop":
                Kc, q = 1, 1.0
                while Kc < Kmax and t + Kc - 1 < b:
                    q *= float(conf[t + Kc - 1])
                    if q < theta:
                        break
                    Kc += 1
            elif policy == "truncate":
                Kc = Kmax
            else:
                raise ValueError(policy)
            Kc = max(1, min(Kc, b - t))
            run = 0
            while run < Kc - 1 and agree[t + run]:
                run += 1
            kept = Kc
            pos = np.arange(t, t + Kc)
            rejected = run + 1
            if alt is not None and rejected < Kc:
                pos[rejected:] = alt[t + rejected:t + Kc]
            routes = A[:, pos] if first_rejected is not None and rejected < Kc else None
            if routes is not None:
                routes[:, rejected] = first_rejected[:, t + rejected]
            if policy == "truncate" and Kc > 1:
                q = np.cumprod(conf[t:t + Kc - 1].astype(np.float64))   # q[j-1] = P(drafts 1..j all right)
                low = np.nonzero(q < theta)[0]
                cut = int(low[0]) + 1 if low.size else Kc               # first position eligible to drop
                for l in range(L):
                    layer = A[l, pos] if routes is None else routes[l]
                    if cut < kept:
                        full = layer[:kept].any(0) & ~in_cache[l]
                        pref = layer[:cut].any(0) & ~in_cache[l]
                        if full.sum() - pref.sum() >= min_extra:
                            kept = cut
                            truncations += 1
                    U = layer[:kept].any(0)
                    m = int((U & ~in_cache[l]).sum())
                    fetch += m
                    rounds += m > 0
                    io_s += cost.round_s(m)
                    pos_layers += kept
                    if C > 0:
                        in_cache[l] |= U
                        key[l, U] = w
                if C > 0:
                    ma._evict_to_capacity(in_cache, key, C)
            else:
                U = (A[:, pos] if routes is None else routes).any(1)        # [L, E]
                miss = (U & ~in_cache).sum(1)
                fetch += int(miss.sum())
                rounds += int((miss > 0).sum())
                io_s += cost.round_s(miss)
                pos_layers += Kc * L
                if C > 0:
                    in_cache |= U
                    key[U] = w
                    ma._evict_to_capacity(in_cache, key, C)
            gained = min(run, kept - 1) + 1
            if policy == "alpha_ema" and Kc > 1:          # observe acceptance of the proposed drafts
                obs = [bool(agree[t + i]) for i in range(min(run + 1, Kc - 1))]
                for o in obs:
                    alpha_hat = (1 - ema) * alpha_hat + ema * o
            k_hist[kept] += 1
            tokens += gained
            windows += 1
            w += 1
            t += gained
    io_total = io_s + windows * window_overhead_s
    return {"policy": policy, "K": K if policy == "fixed" else Kmax, "theta": theta if policy in ("conf_stop", "truncate") else None,
            "capacity": C, "tokens": tokens, "windows": windows,
            "tokens_per_window": tokens / windows, "fetches_per_token": fetch / tokens,
            "rounds_per_token": rounds / tokens, "io_ms_per_token": 1e3 * io_s / tokens,
            "time_ms_per_token_with_overhead": 1e3 * io_total / tokens, "window_overhead_ms": 1e3 * window_overhead_s,
            "verified_positions_per_token": pos_layers / (L * tokens),
            "kept_positions_hist": {str(i): int(c) for i, c in enumerate(k_hist) if c},
            "truncation_events": truncations, "alpha_hat_final": alpha_hat if policy == "alpha_ema" else None}


def substitute_positions(offsets: np.ndarray, domains: list[str], seed: int = 0) -> np.ndarray:
    """alt[j] = a random position in a *different* sequence of the same domain (any sequence if the
    domain has only one), used as the routing of a wrong draft token at j."""
    rng = np.random.default_rng(seed)
    offsets = np.asarray(offsets)
    N = int(offsets[-1])
    alt = np.empty(N, np.int64)
    by_dom: dict[str, list[int]] = {}
    for s, d in enumerate(domains):
        by_dom.setdefault(d, []).append(s)
    for s, d in enumerate(domains):
        a, b = int(offsets[s]), int(offsets[s + 1])
        others = [o for o in by_dom[d] if o != s] or [o for o in range(len(domains)) if o != s] or [s]
        pick = rng.choice(others, size=b - a)
        lo, hi = offsets[pick], offsets[pick + 1]
        alt[a:b] = lo + (rng.random(b - a) * (hi - lo)).astype(np.int64)
    return alt


def per_k_cost_table(A: np.ndarray, offsets: np.ndarray, C: int, cost: IOCost, Kmax: int = 5) -> dict:
    """Mean modelled I/O seconds per window for K = 1..Kmax with every window advancing K tokens
    (the shape of the I/O cost only; acceptance is applied by the controller).  Use calibration data."""
    agree_all = np.ones(A.shape[1], bool)
    out = {}
    for K in range(1, Kmax + 1):
        r = simulate_speculative(A, offsets, agree_all, C, cost, "fixed", K=K, Kmax=Kmax)
        out[K] = r["io_ms_per_token"] * r["tokens_per_window"] / 1e3
    return out


# --------------------------------------------------------------------------------------------------
# 2. Prefetch staging ring
# --------------------------------------------------------------------------------------------------

def simulate_staged(idx: np.ndarray, E: int, C_main: int, S: int, pred: np.ndarray | None, m_admit: int) -> dict:
    """Per-layer demand LRU of C_main experts plus a FIFO staging ring of S experts.

    pred: [L, N, m] lookahead predictions for layer l at token t (-1 = none), ranked best first.
    Only pred[..., :m_admit] are prefetched.  A prefetch that is already resident (cache or ring) costs
    nothing; otherwise it is fetched into the ring.  A demand access that hits the ring promotes the
    expert into the LRU (a metadata move in USM)."""
    L, N, k = idx.shape
    li = np.arange(L)[:, None]
    cache = np.zeros((L, E), bool)
    ckey = np.zeros((L, E))
    ring = np.zeros((L, E), bool)
    rkey = np.zeros((L, E))
    hits_c = hits_r = pf = 0
    for t in range(N):
        if pred is not None and S > 0 and m_admit > 0:
            p = pred[:, t, :m_admit].astype(np.int64)
            valid = p >= 0
            pr, pc = np.broadcast_to(li, p.shape)[valid], p[valid]
            new = ~cache[pr, pc] & ~ring[pr, pc]
            pf += int(np.unique(pr[new] * E + pc[new]).size)
            ring[pr[new], pc[new]] = True
            rkey[pr[new], pc[new]] = t            # FIFO: insertion time; re-predicting does not refresh
            ma._evict_to_capacity(ring, rkey, S)
        ids = idx[:, t, :].astype(np.int64)
        hc = cache[li, ids]
        hr = ring[li, ids] & ~hc
        hits_c += int(hc.sum())
        hits_r += int(hr.sum())
        ring[li, ids] = False
        if C_main > 0:
            cache[li, ids] = True
            ckey[li, ids] = t
            ma._evict_to_capacity(cache, ckey, C_main)
    acc = L * N * k
    demand = acc - hits_c - hits_r
    return {"C_main": C_main, "S": S, "m_admit": m_admit, "hit_rate": (hits_c + hits_r) / acc,
            "demand_misses_per_token": demand / N, "prefetch_fetches_per_token": pf / N,
            "fetches_per_token": (demand + pf) / N, "prefetch_precision": hits_r / max(pf, 1)}


def simulate_lowprio(idx: np.ndarray, E: int, C: int, pred: np.ndarray | None, m_admit: int) -> dict:
    """One per-layer LRU of C experts; prefetched experts enter just above the coldest resident entry
    (LRU-insertion policy) instead of at the most-recently-used end, so an unused guess is the next to go
    and displaces only the coldest demand entry."""
    L, N, k = idx.shape
    li = np.arange(L)[:, None]
    cache = np.zeros((L, E), bool)
    key = np.zeros((L, E))
    pfm = np.zeros((L, E), bool)
    hits = pf = useful = 0
    for t in range(N):
        if pred is not None and m_admit > 0 and C > 0:
            p = pred[:, t, :m_admit].astype(np.int64)
            valid = p >= 0
            pr, pc = np.broadcast_to(li, p.shape)[valid], p[valid]
            new = ~cache[pr, pc]
            pf += int(new.sum())
            lo = np.where(cache, key, np.inf).min(1)                 # coldest resident key per layer
            lo = np.where(np.isfinite(lo), lo, t - 1.0) + 0.5       # just above it: the coldest entry goes first
            cache[pr[new], pc[new]] = True
            key[pr[new], pc[new]] = lo[pr[new]]
            pfm[pr[new], pc[new]] = True
            ma._evict_to_capacity(cache, key, C)
            pfm &= cache
        ids = idx[:, t, :].astype(np.int64)
        h = cache[li, ids]
        hits += int(h.sum())
        useful += int((h & pfm[li, ids]).sum())
        pfm[li, ids] = False
        if C > 0:
            cache[li, ids] = True
            key[li, ids] = t
            ma._evict_to_capacity(cache, key, C)
    acc = L * N * k
    return {"C": C, "m_admit": m_admit, "hit_rate": hits / acc, "demand_misses_per_token": (acc - hits) / N,
            "prefetch_fetches_per_token": pf / N, "fetches_per_token": (acc - hits + pf) / N,
            "prefetch_precision": useful / max(pf, 1)}


def lookahead_pred(lookahead_idx: np.ndarray, d: int, L: int, m: int) -> np.ndarray:
    """Align trace lookahead predictions made at layer l for layer l+d to the target layer: [L, N, m]."""
    N = lookahead_idx.shape[2]
    pf = np.full((L, N, m), -1, dtype=np.int64)
    pf[d:] = lookahead_idx[d - 1, :L - d, :, :m]
    return pf


def capacity_in_k(c_over_k: float, k: int, E: int) -> int:
    return int(min(E, max(0, round(c_over_k * k))))


def solve_break_even(f_ratio: float, K: int) -> float:
    """alpha* such that expected_tokens(alpha*, K) == f_ratio (bisection; nan if unreachable)."""
    if f_ratio <= 1 or f_ratio >= K:
        return float("nan") if f_ratio >= K else 0.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if expected_tokens(mid, K) < f_ratio:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


__all__ = ["IOCost", "acceptance_vector", "expected_tokens", "simulate_speculative", "per_k_cost_table",
           "substitute_positions",
           "simulate_staged", "simulate_lowprio", "lookahead_pred", "capacity_in_k", "solve_break_even"]
