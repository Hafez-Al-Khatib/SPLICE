"""Known-answer tests for the Phase-1 analysis kernels (run: python -I -m unittest discover -s profiling/tests)."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import moe_analysis as ma  # noqa: E402


def one_layer_trace(seq, E, k=1, seq_len=None):
    idx = np.array(seq, dtype=np.int16).reshape(1, -1, k)
    N = idx.shape[1]
    seq_len = seq_len or N
    offs = np.arange(0, N + 1, seq_len, dtype=np.int64)
    return ma.RoutingTrace("t", "t", E, k, [0], idx, offs, ["eval"] * (len(offs) - 1))


class CacheTests(unittest.TestCase):
    SEQ = [0, 1, 0, 2, 1, 3, 0]

    def test_lru_known_answer(self):
        tr = one_layer_trace(self.SEQ, E=4)
        r = ma.simulate_cache(tr.topk_idx, 4, 2, "lru")
        self.assertEqual(r["accesses"], 7)
        self.assertAlmostEqual(r["hit_rate"], 1 / 7)

    def test_opt_known_answer(self):
        tr = one_layer_trace(self.SEQ, E=4)
        r = ma.simulate_cache(tr.topk_idx, 4, 2, "opt")
        self.assertAlmostEqual(r["hit_rate"], 3 / 7)

    def test_lfu_known_answer(self):
        tr = one_layer_trace(self.SEQ, E=4)
        r = ma.simulate_cache(tr.topk_idx, 4, 2, "lfu")
        self.assertAlmostEqual(r["hit_rate"], 2 / 7)

    def test_opt_dominates_lru_lfu(self):
        tr = ma.synthetic_trace(L=3, E=16, k=2, n_seq=2, seq_len=128, seed=3)
        for C in (2, 4, 8):
            opt = ma.simulate_cache(tr.topk_idx, 16, C, "opt")["hit_rate"]
            for pol in ("lru", "lfu"):
                self.assertGreaterEqual(opt + 1e-12, ma.simulate_cache(tr.topk_idx, 16, C, pol)["hit_rate"])

    def test_full_capacity_only_compulsory_misses(self):
        tr = ma.synthetic_trace(L=2, E=8, k=2, n_seq=2, seq_len=64, seed=1)
        r = ma.simulate_cache(tr.topk_idx, 8, 8, "lru")
        distinct = sum(len(np.unique(tr.topk_idx[l])) for l in range(2))
        self.assertEqual(r["demand_misses"], distinct)

    def test_static_hot_set(self):
        tr = one_layer_trace(self.SEQ, E=4)
        counts = ma.expert_counts(tr.topk_idx, 4)  # 0:3, 1:2, 2:1, 3:1
        sets = ma.static_hot_sets(counts, 2)
        r = ma.simulate_cache(tr.topk_idx, 4, 2, "static", static_sets=sets)
        self.assertAlmostEqual(r["hit_rate"], 5 / 7)

    def test_spec_batch_K1_matches_lru(self):
        tr = ma.synthetic_trace(L=3, E=16, k=2, n_seq=2, seq_len=64, seed=5)
        sim = ma.spec_batch_cache_sim(tr, Ks=(1,), fracs=(0.25,))["cap25_K1"]
        lru = ma.simulate_cache(tr.topk_idx, 16, 4, "lru")
        self.assertAlmostEqual(sim["fetches_per_token"], lru["demand_misses"] / tr.N)

    def test_prefetch_perfect_oracle_removes_demand_misses(self):
        # Prefetching exactly the experts that will be used turns every access into a hit.
        tr = ma.synthetic_trace(L=3, E=16, k=2, n_seq=1, seq_len=64, seed=2)
        r = ma.simulate_cache(tr.topk_idx, 16, 4, "lru", prefetch=tr.topk_idx)
        self.assertEqual(r["demand_misses"], 0)
        # every newly prefetched expert is consumed by the same token
        self.assertEqual(r["useful_prefetches"], r["prefetch_fetches"])


class DedupMarkovTests(unittest.TestCase):
    def test_dedup_known_answer(self):
        tr = one_layer_trace([0, 1, 1, 2, 0, 1, 3, 4], E=8, k=2)
        d = ma.dedup_stats(tr, Ks=(1, 2, 4))
        self.assertAlmostEqual(d["K1"]["R_dedup"], 1.0)
        self.assertAlmostEqual(d["K2"]["unique_experts_per_layer"], 3.5)
        self.assertAlmostEqual(d["K2"]["R_dedup"], 0.875)
        self.assertAlmostEqual(d["K4"]["R_dedup"], 5 / 8)

    def test_uniform_baseline_matches_monte_carlo(self):
        rng = np.random.default_rng(0)
        E, k, N = 60, 4, 4096
        idx = np.stack([rng.choice(E, k, replace=False) for _ in range(N)]).astype(np.int16)[None]
        tr = ma.RoutingTrace("r", "r", E, k, [0], idx, np.array([0, N]), ["eval"])
        d = ma.dedup_stats(tr, Ks=(4,))["K4"]
        self.assertAlmostEqual(d["unique_experts_per_layer"], d["baseline_uniform_unique"], delta=0.15)
        self.assertAlmostEqual(d["temporal_locality_gain"], 0.0, delta=0.02)

    def test_markov_counts_and_probs(self):
        idx = np.array([[[0], [0], [1]], [[2], [2], [0]]], dtype=np.int16)  # [L=2, N=3, k=1]
        C = ma.markov_counts(idx, 3, 1)
        self.assertEqual(C.shape, (1, 3, 3))
        self.assertEqual(C[0, 0, 2], 2)
        self.assertEqual(C[0, 1, 0], 1)
        P = ma.markov_probs(C)
        np.testing.assert_allclose(P[0, 0], [0, 0, 1])
        np.testing.assert_allclose(P[0, 1], [1, 0, 0])

    def test_markov_predictor_beats_random_on_synthetic(self):
        tr = ma.synthetic_trace(L=4, E=32, k=4, n_seq=8, seq_len=128, markov=0.6, sticky=0.0, seed=7)
        calib, ev = tr.select(["calib"]), tr.select(["eval"])
        res = ma.lookahead_eval(calib, ev, distances=(1,), m_mults=(1,))["predictors"]["d1_m4"]
        self.assertGreater(res["markov_recall"], res["random_recall"] + 0.05)


class TraceIOTests(unittest.TestCase):
    def test_select_and_roundtrip(self):
        tr = ma.synthetic_trace(L=2, E=8, k=2, n_seq=4, seq_len=16, seed=0)
        sub = tr.select(["eval"])
        self.assertEqual(sub.N, 32)
        self.assertEqual(sub.seq_domain, ["eval", "eval"])
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.npz"
            tr.save(p)
            back = ma.RoutingTrace.load(p)
        np.testing.assert_array_equal(back.topk_idx, tr.topk_idx)
        self.assertEqual(back.seq_domain, tr.seq_domain)

    def test_concat_equals_original(self):
        tr = ma.synthetic_trace(L=3, E=8, k=2, n_seq=4, seq_len=16, seed=4)
        a, b = tr.select(["calib"]), tr.select(["eval"])
        m = ma.RoutingTrace.concat([a, b])
        self.assertEqual(m.N, tr.N)
        self.assertEqual(m.seq_domain, a.seq_domain + b.seq_domain)
        np.testing.assert_array_equal(m.select(["eval"]).topk_idx, b.topk_idx)
        np.testing.assert_array_equal(m.topk_w[:, :a.N], a.topk_w)

    def test_acceptance_stats(self):
        tgt = np.array([1, 2, 3, 4, 5, 0], dtype=np.int32)
        dft = np.array([1, 2, 9, 4, 5, 0], dtype=np.int32)
        a = ma.acceptance_stats(tgt, dft, np.array([0, 6]), Ks=(2,))
        self.assertAlmostEqual(a["alpha_top1_agreement"], 4 / 5)
        # windows of 2 over 5 positions: [1,1]->3 tokens, [0,1]->1 token
        self.assertAlmostEqual(a["K2"]["tokens_per_step_empirical"], 2.0)


if __name__ == "__main__":
    unittest.main()
