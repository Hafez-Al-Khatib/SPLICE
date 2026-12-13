"""Tests for the Stage-1 simulators (run: python -I -m unittest discover -s profiling/tests)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import moe_analysis as ma  # noqa: E402
import spec_sim as ss  # noqa: E402


def synth(seed=0, seq_len=128):
    tr = ma.synthetic_trace(L=4, E=32, k=4, n_seq=4, seq_len=seq_len, seed=seed)
    return tr, ma.multi_hot(tr.topk_idx, tr.num_experts)


COST = ss.IOCost(bytes_per_expert=2e6)


class SpeculativeTests(unittest.TestCase):
    def test_measured_overrides_only_the_first_rejection(self):
        a = np.eye(5, dtype=bool)[None, :3, :]
        measured = np.zeros_like(a)
        measured[0, 1, 3] = True
        measured[0, 2, 4] = True
        alt = np.array([0, 2, 0])
        opts = (a, np.array([0, 3]), np.array([False, True, False]), 0, COST)
        r = ss.simulate_speculative(*opts, K=3, alt=alt, first_rejected=measured)
        self.assertEqual(r["fetches_per_token"], 4 / 3)
        self.assertEqual(r, ss.simulate_speculative(*opts, policy="truncate", Kmax=3,
                                                   conf=np.ones(3), theta=0, alt=alt, first_rejected=measured)
                         | {"policy": "fixed", "theta": None})

    def test_k1_equals_lru(self):
        tr, A = synth()
        agree = np.zeros(tr.N, bool)
        r = ss.simulate_speculative(A, tr.seq_offsets, agree, 8, COST, "fixed", K=1)
        lru = ma.simulate_cache(tr.topk_idx, tr.num_experts, 8, "lru")
        self.assertEqual(r["tokens"], tr.N)
        self.assertAlmostEqual(r["fetches_per_token"], lru["demand_misses_per_token"])

    def test_all_accepted_matches_spec_batch(self):
        tr, A = synth()
        r = ss.simulate_speculative(A, tr.seq_offsets, np.ones(tr.N, bool), 8, COST, "fixed", K=4)
        ref = ma.spec_batch_cache_sim(tr, Ks=(4,), fracs=(0.25,))["cap25_K4"]
        self.assertEqual(r["tokens"], tr.N)
        self.assertAlmostEqual(r["tokens_per_window"], 4.0)
        self.assertAlmostEqual(r["fetches_per_token"], ref["fetches_per_token"])
        self.assertAlmostEqual(r["rounds_per_token"], ref["io_rounds_per_token"])

    def test_tokens_cover_every_position(self):
        tr, A = synth(seed=3)
        rng = np.random.default_rng(1)
        agree = ss.acceptance_vector(rng.integers(0, 2, tr.N), np.ones(tr.N, int), tr.seq_offsets)
        conf = rng.random(tr.N).astype(np.float32)
        for kw in ({"policy": "fixed", "K": 3}, {"policy": "conf_stop", "theta": 0.4},
                   {"policy": "truncate", "theta": 0.4}):
            r = ss.simulate_speculative(A, tr.seq_offsets, agree, 8, COST, conf=conf, Kmax=5, **kw)
            self.assertEqual(r["tokens"], tr.N, kw)

    def test_truncate_with_zero_threshold_is_fixed_kmax(self):
        tr, A = synth(seed=2)
        rng = np.random.default_rng(0)
        agree = rng.random(tr.N) < 0.7
        conf = rng.random(tr.N).astype(np.float32)
        a = ss.simulate_speculative(A, tr.seq_offsets, agree, 8, COST, "truncate", Kmax=4, conf=conf, theta=0.0)
        b = ss.simulate_speculative(A, tr.seq_offsets, agree, 8, COST, "fixed", K=4)
        self.assertEqual(a["truncation_events"], 0)
        for f in ("tokens", "windows", "fetches_per_token", "rounds_per_token"):
            self.assertAlmostEqual(a[f], b[f])

    def test_conf_stop_with_threshold_above_one_is_k1(self):
        tr, A = synth()
        conf = np.full(tr.N, 0.9, np.float32)
        a = ss.simulate_speculative(A, tr.seq_offsets, np.ones(tr.N, bool), 8, COST, "conf_stop",
                                    Kmax=5, conf=conf, theta=1.1)
        b = ss.simulate_speculative(A, tr.seq_offsets, np.ones(tr.N, bool), 8, COST, "fixed", K=1)
        self.assertAlmostEqual(a["fetches_per_token"], b["fetches_per_token"])

    def test_alpha_ema_prefers_k1_when_drafts_always_fail(self):
        tr, A = synth()
        table = {K: 1e-3 * K for K in range(1, 6)}       # I/O cost grows linearly with K
        r = ss.simulate_speculative(A, tr.seq_offsets, np.zeros(tr.N, bool), 8, COST, "alpha_ema",
                                    Kmax=5, cost_table=table, alpha0=0.0)
        h = r["kept_positions_hist"]
        self.assertEqual(set(h), {"1", "2"})                 # K = 2 only in exploration windows
        self.assertAlmostEqual(h["2"] / r["windows"], 1 / 16, delta=0.01)
        self.assertEqual(r["tokens"], tr.N)

    def test_expected_tokens_and_break_even(self):
        self.assertAlmostEqual(ss.expected_tokens(0.754, 4), 1 + 0.754 + 0.754 ** 2 + 0.754 ** 3)
        self.assertAlmostEqual(ss.solve_break_even(192.4 / 53.7, 4), 0.927, places=3)
        self.assertEqual(ss.expected_tokens(1.0, 4), 4.0)


class SubstituteTests(unittest.TestCase):
    def test_substitutes_come_from_other_sequences_of_the_same_domain(self):
        tr, A = synth()
        alt = ss.substitute_positions(tr.seq_offsets, tr.seq_domain, seed=0)
        seq_of = np.searchsorted(tr.seq_offsets, np.arange(tr.N), side="right") - 1
        self.assertTrue((seq_of[alt] != seq_of).all())
        dom = np.array(tr.seq_domain)
        self.assertTrue((dom[seq_of[alt]] == dom[seq_of]).all())

    def test_substitution_is_inert_when_every_draft_is_accepted(self):
        tr, A = synth()
        alt = ss.substitute_positions(tr.seq_offsets, tr.seq_domain, seed=0)
        ok = np.ones(tr.N, bool)
        a = ss.simulate_speculative(A, tr.seq_offsets, ok, 8, COST, "fixed", K=4, alt=alt)
        b = ss.simulate_speculative(A, tr.seq_offsets, ok, 8, COST, "fixed", K=4)
        self.assertAlmostEqual(a["fetches_per_token"], b["fetches_per_token"])


class StagingTests(unittest.TestCase):
    def test_no_ring_equals_lru(self):
        tr, _ = synth()
        r = ss.simulate_staged(tr.topk_idx, tr.num_experts, 8, 0, None, 0)
        lru = ma.simulate_cache(tr.topk_idx, tr.num_experts, 8, "lru")
        self.assertAlmostEqual(r["demand_misses_per_token"], lru["demand_misses_per_token"])
        self.assertAlmostEqual(r["fetches_per_token"], lru["demand_misses_per_token"])

    def test_perfect_prediction_removes_demand_misses(self):
        tr, _ = synth()
        pred = tr.topk_idx.astype(np.int64)               # oracle: predict exactly the experts used next
        r = ss.simulate_staged(tr.topk_idx, tr.num_experts, 8, tr.top_k, pred, tr.top_k)
        self.assertEqual(r["demand_misses_per_token"], 0.0)
        self.assertAlmostEqual(r["prefetch_precision"], 1.0)

    def test_wrong_prefetches_do_not_touch_demand_cache(self):
        tr, _ = synth()
        bad = np.full(tr.topk_idx.shape, -1, np.int64)
        bad[..., 0] = 31                                  # always predict one expert the trace may not use
        base = ss.simulate_staged(tr.topk_idx, tr.num_experts, 8, 0, None, 0)
        r = ss.simulate_staged(tr.topk_idx, tr.num_experts, 8, 1, bad, 1)
        self.assertLessEqual(r["demand_misses_per_token"], base["demand_misses_per_token"])

    def test_capacity_in_k(self):
        self.assertEqual(ss.capacity_in_k(3, 8, 128), 24)
        self.assertEqual(ss.capacity_in_k(4, 8, 32), 32)
        self.assertEqual(ss.capacity_in_k(5, 8, 32), 32)


if __name__ == "__main__":
    unittest.main()
