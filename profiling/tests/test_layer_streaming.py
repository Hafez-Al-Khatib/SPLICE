"""End-to-end check of the layer-streaming tracer against the stock transformers forward pass.

For each supported MoE architecture a tiny random-weight model is built from a config (no download),
saved as safetensors, traced layer-by-layer with LayerStreamingTracer, and compared with a full
in-memory forward of the same weights: routed expert sets per (layer, token), router-reconstruction
self-check, and final-token argmax/NLL must agree.  Random weights make the routing statistics
meaningless, but they exercise exactly the code paths used on Qwen1.5-MoE / DeepSeek-V2-Lite etc.

Run: python -I -m unittest discover -s profiling/tests -p "test_layer_streaming.py" -v
"""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import torch
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM
except Exception:  # pragma: no cover
    torch = None

COMMON = dict(vocab_size=512, hidden_size=64, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
              max_position_embeddings=256, rms_norm_eps=1e-6, tie_word_embeddings=False)
TINY = {
    "qwen2_moe": dict(intermediate_size=128, moe_intermediate_size=32, shared_expert_intermediate_size=64,
                      num_experts=8, num_experts_per_tok=2, decoder_sparse_step=1, norm_topk_prob=False),
    "qwen3_moe": dict(intermediate_size=128, moe_intermediate_size=32, num_experts=8, num_experts_per_tok=2,
                      decoder_sparse_step=1, norm_topk_prob=True, head_dim=16),
    "olmoe": dict(intermediate_size=32, num_experts=8, num_experts_per_tok=2),
    "mixtral": dict(intermediate_size=32, num_local_experts=8, num_experts_per_tok=2),
    "granitemoe": dict(intermediate_size=32, num_local_experts=8, num_experts_per_tok=2, embedding_multiplier=12.0,
                       residual_multiplier=0.22, attention_multiplier=0.0078125, logits_scaling=6.0),
    # MLA attention: num_key_value_heads must equal num_attention_heads (as in DeepSeek-V2-Lite: 16/16)
    "deepseek_v2": dict(num_key_value_heads=4, intermediate_size=128, moe_intermediate_size=32, n_routed_experts=8, n_shared_experts=1,
                        num_experts_per_tok=2, first_k_dense_replace=1, kv_lora_rank=16, q_lora_rank=None,
                        qk_rope_head_dim=8, qk_nope_head_dim=8, v_head_dim=16, topk_method="greedy", n_group=1,
                        topk_group=1, norm_topk_prob=False, routed_scaling_factor=1.0, rope_scaling=None),
}


@unittest.skipIf(torch is None, "torch/transformers not installed")
class LayerStreamingTests(unittest.TestCase):
    def test_rejected_routing_filenames_separate_draft_models(self):
        from rejected_routing import routing_filename
        trace = Path("target_trace.npz")
        draft_a = routing_filename(trace, "Qwen/Qwen3-0.6B")
        draft_b = routing_filename(trace, "Qwen/Qwen2.5-0.5B")
        self.assertRegex(draft_a, r"^target_trace_rejected_Qwen_Qwen3-0\.6B_[a-f0-9]{16}\.npz$")
        self.assertNotEqual(draft_a, draft_b)
        self.assertNotEqual(draft_a, routing_filename(trace, "Qwen_Qwen3-0.6B"))
        self.assertEqual(routing_filename(trace, None), "target_trace_rejected.npz")

    def test_bf16_granite_logits_scale_before_fp32_nll(self):
        import moe_trace
        cfg = AutoConfig.for_model("granitemoe", **{**COMMON, **TINY["granitemoe"]})
        ref = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa").to(torch.bfloat16).eval()
        ids = torch.tensor([[1, 2, 3, 4]])
        with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
            ref.save_pretrained(tmp, safe_serialization=True)
            tracer = moe_trace.LayerStreamingTracer(Path(tmp), dtype="bf16")
            tracer.trace([ids[0].numpy()], batch_seqs=1)
            hidden = tracer.model.model(input_ids=ids, use_cache=False).last_hidden_state
            logits = ref.lm_head(hidden) / ref.config.logits_scaling
            expected = -logits.float().log_softmax(-1)[0, :-1].gather(1, ids[:, 1:].T).squeeze(1)
            np.testing.assert_array_equal(tracer.buf.nll[:-1], expected.numpy())
            tracer.close()

    def test_packed_rejections_match_independent_prefixes(self):
        import moe_trace
        from rejected_routing import collect_routes
        cfg = AutoConfig.for_model("qwen2_moe", **{**COMMON, **TINY["qwen2_moe"]})
        torch.manual_seed(0)
        ref = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa")
        seqs = np.arange(24).reshape(2, 12)
        draft = seqs.copy()
        draft[:, [0, 4, 8, 11]] += 32
        with tempfile.TemporaryDirectory() as tmp:
            ref.save_pretrained(tmp, safe_serialization=True)
            tracer = moe_trace.LayerStreamingTracer(Path(tmp), lookahead=0)
            positions, _, same = collect_routes(tracer, seqs, draft, seqs, validation_count=6)
            np.testing.assert_array_equal(positions, [1, 5, 9, 13, 17, 21])
            self.assertTrue(same.all())
            tracer.close()

    def test_bf16_qwen3_routes_in_fp32_and_releases_layers(self):
        import moe_trace
        cfg = AutoConfig.for_model("qwen3_moe", **{**COMMON, **TINY["qwen3_moe"]})
        torch.manual_seed(0)
        ref = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa").to(torch.bfloat16)
        with tempfile.TemporaryDirectory() as tmp:
            ref.save_pretrained(tmp, safe_serialization=True)
            tracer = moe_trace.LayerStreamingTracer(Path(tmp), lookahead=1, dtype="bf16")
            norm = tracer.layers[0].post_attention_layernorm
            gate = tracer.layers[0].mlp.gate
            seen = []
            weights = []
            for mod in (norm, gate):
                tracer._hooks.append(mod.register_forward_pre_hook(
                    lambda mod, args: seen.append((mod.weight.dtype, args[0].dtype))))
            def capture_weights(mod, args, logits):
                top = logits.softmax(-1, dtype=torch.float32).topk(cfg.num_experts_per_tok, dim=-1).values
                weights.append((top / top.sum(-1, keepdim=True)).bfloat16().float().numpy())

            tracer._hooks.append(gate.register_forward_hook(capture_weights))
            trim = Mock()
            with patch.object(moe_trace, "_malloc_trim", return_value=trim):
                tracer.trace([np.arange(16)], batch_seqs=1)
            self.assertEqual(seen, [(torch.float32, torch.float32)] * 2)
            self.assertEqual(tracer.buf.d0_agree, [48, 48])
            np.testing.assert_array_equal(tracer.buf.topk_w[0], weights[0])
            self.assertEqual(tracer.model.model.embed_tokens.weight.dtype, torch.bfloat16)
            self.assertTrue(all(p.is_meta for layer in tracer.layers for p in layer.parameters()))
            self.assertFalse(tracer.store._open)
            trim.assert_called_once_with(0)
            tracer.close()

    def _run(self, arch):
        import moe_trace
        tmp = Path(tempfile.mkdtemp(prefix=f"splice_tiny_{arch}_"))
        try:
            cfg = AutoConfig.for_model(arch, **{**COMMON, **TINY[arch]})
            torch.manual_seed(0)
            ref = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa").float().eval()
            with torch.no_grad():  # sharpen routers so near-ties do not make the comparison flaky
                for n, p in ref.named_parameters():
                    if n.endswith(moe_trace.ARCH_SPECS[arch]["gate"] + ".weight"):
                        p.mul_(20.0)
            ref.save_pretrained(tmp, safe_serialization=True)
            spec = moe_trace.ARCH_SPECS[arch]
            k = int(getattr(cfg, spec["k"]))
            # reference routing via hooks on the same gate modules
            ref_sel = {}

            def mk(li):
                def h(mod, args, out):
                    if isinstance(out, tuple) and not torch.is_floating_point(out[0]):
                        ref_sel[li] = out[0].reshape(-1, k)
                    else:
                        t = out[0] if isinstance(out, tuple) else out
                        ref_sel[li] = t.reshape(-1, t.shape[-1]).topk(k, dim=-1).indices
                return h
            hooks = []
            for li, layer in enumerate(ref.model.layers):
                try:
                    hooks.append(layer.get_submodule(spec["gate"]).register_forward_hook(mk(li)))
                except AttributeError:
                    pass
            rng = np.random.default_rng(1)
            seqs = [rng.integers(0, COMMON["vocab_size"], 32).astype(np.int64) for _ in range(3)]
            ids = torch.from_numpy(np.stack(seqs))
            with torch.no_grad():
                ref_logits = ref(input_ids=ids, use_cache=False).logits
            for h in hooks:
                h.remove()
            tracer = moe_trace.LayerStreamingTracer(tmp, lookahead=1)
            lens, N = tracer.trace(seqs, batch_seqs=2, compute_logits=True)
            self.assertEqual(N, 3 * 32)
            self.assertEqual(sorted(ref_sel), tracer.moe_layers)
            for i, li in enumerate(tracer.moe_layers):
                got = np.sort(tracer.buf.topk_idx[i], -1)
                want = np.sort(ref_sel[li].numpy(), -1)
                agree = (got == want).all(-1).mean()
                self.assertGreaterEqual(agree, 0.99, f"{arch} layer {li}: routing agreement {agree:.3f}")
            d0 = tracer.buf.d0_agree[0] / tracer.buf.d0_agree[1]
            self.assertGreaterEqual(d0, 0.99, f"{arch}: router reconstruction {d0:.3f}")
            top1_ref = ref_logits.argmax(-1).reshape(-1).numpy()
            self.assertGreaterEqual((tracer.buf.top1 == top1_ref).mean(), 0.99, f"{arch}: argmax mismatch")
            lp = torch.log_softmax(ref_logits.float(), -1)
            tgt = ids[:, 1:]
            nll_ref = -lp[:, :-1].gather(-1, tgt.unsqueeze(-1)).squeeze(-1).reshape(-1).numpy()
            nll_got = tracer.buf.nll.reshape(3, 32)[:, :-1].reshape(-1)
            np.testing.assert_allclose(nll_got, nll_ref, rtol=1e-3, atol=1e-3)
            tracer.close()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


for _arch in TINY:
    setattr(LayerStreamingTests, f"test_{_arch}", (lambda a: lambda self: self._run(a))(_arch))

if __name__ == "__main__":
    unittest.main()
