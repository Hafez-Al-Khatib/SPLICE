"""Routing-trace collection for natively sparse MoE checkpoints (Hugging Face transformers, CPU).

Layer streaming: the model skeleton is built on the ``meta`` device and every decoder layer is
materialised from the (memory-mapped) safetensors shards immediately before it runs and released
right after (forward pre/post hooks). No offload copies are written. On Linux/glibc the tracer
periodically trims the allocator; launching with MALLOC_MMAP_THRESHOLD_=131072 additionally keeps
glibc's mmap threshold from rising when allocating and freeing many FP32 expert tensors. The
default uses the stock FP32 forward; BF16 uses FP32 RMSNorm and routing, with BF16 layer activations.

Captured per MoE layer and token: the k routed experts, their routing weights, and router-lookahead
predictions gate_{l+d}(RMSNorm_{l+d}(h_l)) for d = 0..D (d = 0 is a self-check of the RMSNorm/gate
reconstruction and must reproduce the real routing).  Optionally the final logits are reduced to
per-token argmax and NLL (perplexity sanity check + speculative-acceptance proxy).
"""
from __future__ import annotations

import ctypes
import gc
import json
import sys
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from moe_analysis import RoutingTrace
from splice_common import log

# Routing semantics of the supported architectures (transformers 4.5x module layout).
ARCH_SPECS = {
    "qwen2_moe": dict(gate="mlp.gate", E="num_experts", k="num_experts_per_tok", method="softmax_topk",
                      inter="moe_intermediate_size", shared_inter="shared_expert_intermediate_size"),
    "qwen3_moe": dict(gate="mlp.gate", E="num_experts", k="num_experts_per_tok", method="softmax_topk",
                      inter="moe_intermediate_size"),
    "olmoe": dict(gate="mlp.gate", E="num_experts", k="num_experts_per_tok", method="softmax_topk",
                  inter="intermediate_size"),
    "mixtral": dict(gate="block_sparse_moe.gate", E="num_local_experts", k="num_experts_per_tok",
                    method="softmax_topk", inter="intermediate_size"),
    "granitemoe": dict(gate="block_sparse_moe.router.layer", E="num_local_experts", k="num_experts_per_tok",
                       method="logits_topk", inter="intermediate_size"),
    "deepseek_v2": dict(gate="mlp.gate", E="n_routed_experts", k="num_experts_per_tok", method="deepseek",
                        inter="moe_intermediate_size", n_shared="n_shared_experts"),
}
NORM = "post_attention_layernorm"

# ----------------------------------------------------------------------------------------------
# Corpora
# ----------------------------------------------------------------------------------------------
CORPORA = {  # domain -> (dataset short name in fetch_assets.DATASETS, text builder)
    "calib": "wikitext2_train",
    "wikitext2": "wikitext2",
    "gsm8k": "gsm8k",
    "humaneval": "humaneval",
}


def _dataset_file(short: str) -> Path:
    import fetch_assets
    return fetch_assets.dataset_path(short)


def corpus_text(domain: str, max_chars: int = 2_000_000) -> str:
    import pyarrow.parquet as pq
    tab = pq.read_table(_dataset_file(CORPORA[domain])).to_pydict()
    if domain in ("calib", "wikitext2"):
        text = "\n\n".join(tab["text"])
    elif domain == "gsm8k":
        text = "\n\n".join(f"Question: {q}\nAnswer: {a}" for q, a in zip(tab["question"], tab["answer"]))
    elif domain == "humaneval":
        text = "\n\n".join(p + s for p, s in zip(tab["prompt"], tab["canonical_solution"]))
    else:
        raise ValueError(domain)
    return text[:max_chars]


def make_sequences(tokenizer, domain: str, n_tokens: int, seq_len: int) -> list[np.ndarray]:
    """Fixed-length, padding-free chunks (teacher forcing). A BOS token is prepended iff the
    tokenizer adds one by default."""
    probe = tokenizer("a", add_special_tokens=True)["input_ids"]
    bos = tokenizer.bos_token_id if (tokenizer.bos_token_id is not None and probe and probe[0] == tokenizer.bos_token_id) else None
    body = seq_len - (1 if bos is not None else 0)
    n_seq = max(1, n_tokens // seq_len)
    text = corpus_text(domain, max_chars=max(200_000, n_seq * body * 8))
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    seqs = []
    for i in range(n_seq):
        chunk = ids[i * body:(i + 1) * body]
        if len(chunk) < body:
            break
        seqs.append(np.array(([bos] if bos is not None else []) + chunk, dtype=np.int64))
    if len(seqs) < n_seq:
        log(f"WARNING: {domain}: only {len(seqs)} of {n_seq} sequences available")
    return seqs


# ----------------------------------------------------------------------------------------------
# Safetensors access
# ----------------------------------------------------------------------------------------------
class TensorStore:
    def __init__(self, model_dir: Path):
        from safetensors import safe_open
        self.dir = Path(model_dir)
        idx = self.dir / "model.safetensors.index.json"
        if idx.exists():
            self.weight_map = json.loads(idx.read_text())["weight_map"]
        else:
            files = sorted(self.dir.glob("*.safetensors"))
            self.weight_map = {}
            for f in files:
                with safe_open(f, framework="pt") as h:
                    self.weight_map.update({k: f.name for k in h.keys()})
        self._open = {}
        self._safe_open = safe_open
        self.bytes_read = 0

    def _h(self, fname: str):
        if fname not in self._open:
            self._open[fname] = self._safe_open(self.dir / fname, framework="pt", device="cpu")
        return self._open[fname]

    def get(self, key: str, dtype=torch.float32, *, copy: bool = False) -> torch.Tensor:
        t = self._h(self.weight_map[key]).get_tensor(key)
        self.bytes_read += t.numel() * t.element_size()
        return t.to(dtype, copy=copy)

    def close(self) -> None:
        self._open.clear()

    def keys_with_prefix(self, prefix: str) -> list[str]:
        return [k for k in self.weight_map if k.startswith(prefix)]


def resolve_model_dir(model: str) -> tuple[Path, str | None]:
    """Local dir > robust_fetch dir (~/.cache/splice_models/<org--name>) > Hugging Face cache."""
    p = Path(model).expanduser()
    if p.exists():
        meta = p / "splice_fetch.json"
        return p, (json.loads(meta.read_text()).get("revision") if meta.exists() else None)
    from huggingface_hub import snapshot_download
    import fetch_assets
    repo = fetch_assets.MODELS.get(model, model)
    robust = Path.home() / ".cache" / "splice_models" / repo.replace("/", "--")
    if (robust / "splice_fetch.json").exists() and json.loads((robust / "splice_fetch.json").read_text()).get("complete"):
        return robust, json.loads((robust / "splice_fetch.json").read_text()).get("revision")
    d = Path(snapshot_download(repo_id=repo, local_files_only=True, allow_patterns=fetch_assets.MODEL_ALLOW,
                               ignore_patterns=fetch_assets.MODEL_DENY))
    return d, d.name  # snapshot dir name == commit sha


# ----------------------------------------------------------------------------------------------
# Layer-streaming tracer
# ----------------------------------------------------------------------------------------------
def _rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


@lru_cache(maxsize=1)
def _malloc_trim():
    if sys.platform.startswith("linux"):
        try:
            trim = ctypes.CDLL("libc.so.6").malloc_trim
        except (AttributeError, OSError):
            return None
        trim.argtypes = [ctypes.c_size_t]
        trim.restype = ctypes.c_int
        return trim
    return None


def _release_parameters(mod: torch.nn.Module) -> None:
    for sub in mod.modules():
        for name, param in sub._parameters.items():
            if param is not None and not param.is_meta:
                sub._parameters[name] = torch.nn.Parameter(
                    torch.empty(param.shape, dtype=param.dtype, device="meta"), requires_grad=False)


@dataclass
class TraceBuffers:
    topk_idx: np.ndarray
    topk_w: np.ndarray
    lookahead: np.ndarray          # [D, L, N, m]
    d0_agree: list                 # self-check counts
    top1: np.ndarray
    nll: np.ndarray


class LayerStreamingTracer:
    def __init__(self, model_dir: Path, lookahead: int = 3, threads: int | None = None, dtype: str = "fp32"):
        from transformers import AutoConfig, AutoModelForCausalLM
        if threads:
            torch.set_num_threads(threads)
        self.store = TensorStore(model_dir)
        cfg = AutoConfig.from_pretrained(model_dir)  # native classes only (no trust_remote_code)
        if cfg.model_type not in ARCH_SPECS:
            raise NotImplementedError(f"model_type {cfg.model_type!r} not supported; add it to ARCH_SPECS")
        self.cfg, self.spec = cfg, ARCH_SPECS[cfg.model_type]
        self.dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[dtype]
        if self.spec["method"] == "deepseek" and getattr(cfg, "topk_method", "greedy") not in ("greedy", "group_limited_greedy"):
            raise NotImplementedError(f"deepseek topk_method {cfg.topk_method}")
        self.E, self.k = int(getattr(cfg, self.spec["E"])), int(getattr(cfg, self.spec["k"]))
        cfg._attn_implementation = "sdpa"  # SDPA with mask=None => causal attention (no padding used)
        with torch.device("meta"):
            self.model = AutoModelForCausalLM.from_config(cfg, dtype=self.dtype, attn_implementation="sdpa")
        self.model.eval()
        base = self.model.model
        self.layers = base.layers
        # MoE layers = decoder layers that own a router of shape [E, H]
        self.moe_layers = []
        for li, layer in enumerate(self.layers):
            try:
                g = layer.get_submodule(self.spec["gate"])
                if tuple(g.weight.shape) == (self.E, cfg.hidden_size):
                    self.moe_layers.append(li)
            except AttributeError:
                pass
        self.L = len(self.moe_layers)
        self.moe_pos = {li: i for i, li in enumerate(self.moe_layers)}
        # Non-layer weights (embeddings, final norm, lm_head) -> CPU
        self.fp32_weights = set()
        if self.dtype == torch.bfloat16:
            self.fp32_weights = {f"{name}.weight" for name, mod in self.model.named_modules()
                                 if type(mod).__name__.endswith("RMSNorm")}
            self.fp32_weights.update(f"model.layers.{li}.{self.spec['gate']}.weight" for li in self.moe_layers)
        top = {k: self.store.get(k, self._weight_dtype(k), copy=True)
               for k in self.store.weight_map if not k.startswith("model.layers.")}
        missing, unexpected = self.model.load_state_dict(top, strict=False, assign=True)
        if unexpected:
            raise RuntimeError(f"unexpected non-layer keys: {unexpected[:5]}")
        if getattr(cfg, "tie_word_embeddings", False):
            self.model.lm_head.weight = base.embed_tokens.weight
        # Re-create buffer-only modules (rotary embeddings) that were built on meta — at model level
        # and inside decoder layers (e.g. Qwen2-MoE keeps one rotary module per attention block).
        # These non-persistent buffers are not in the checkpoint and stay resident across batches.
        for name, mod in list(self.model.named_modules()):
            if any(b.is_meta for b in mod.buffers(recurse=False)):
                parent_name, _, child = name.rpartition(".")
                parent = self.model.get_submodule(parent_name) if parent_name else self.model
                setattr(parent, child, type(mod)(config=cfg, device="cpu"))
        left = [n for n, p in self.model.named_parameters() if p.is_meta and not n.startswith("model.layers.")]
        if left:
            raise RuntimeError(f"parameters still on meta after load: {left[:5]}")
        # Router + norm weights of every MoE layer (for lookahead)
        self.gate_w = [self.store.get(f"model.layers.{li}.{self.spec['gate']}.weight", copy=True) for li in self.moe_layers]
        self.norm_w = [self.store.get(f"model.layers.{li}.{NORM}.weight", copy=True) for li in self.moe_layers]
        self.store.close()
        self.eps = float(getattr(cfg, "rms_norm_eps", 1e-6))
        self.D = lookahead
        self.m = 2 * self.k
        self.timing = {"load_s": 0.0, "compute_s": 0.0, "lookahead_s": 0.0}
        self._t_layer = 0.0
        self._hooks = []
        self._install_hooks()

    def _weight_dtype(self, key: str) -> torch.dtype:
        return torch.float32 if key in self.fp32_weights else self.dtype

    # -- routing semantics ------------------------------------------------------------------
    def select(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (topk indices [T,k], routing weights [T,k]) exactly as the model applies them."""
        m, k, cfg = self.spec["method"], self.k, self.cfg
        if m == "softmax_topk":
            probs = logits.softmax(-1)
            w, idx = probs.topk(k, dim=-1)
            if getattr(cfg, "norm_topk_prob", False):
                w = w / w.sum(-1, keepdim=True)
        elif m == "logits_topk":  # GraniteMoE: top-k on logits, softmax over the selected k
            tl, idx = logits.topk(k, dim=-1)
            w = tl.softmax(-1)
        elif m == "deepseek":
            scores = logits.softmax(-1)
            if getattr(cfg, "topk_method", "greedy") == "group_limited_greedy":
                T = scores.shape[0]
                g = scores.view(T, cfg.n_group, -1).max(-1).values
                gi = g.topk(cfg.topk_group, dim=-1).indices
                gm = torch.zeros_like(g).scatter_(1, gi, 1)
                sm = gm.unsqueeze(-1).expand(T, cfg.n_group, self.E // cfg.n_group).reshape(T, -1)
                scores = scores.masked_fill(~sm.bool(), 0.0)
            w, idx = scores.topk(k, dim=-1)
            if getattr(cfg, "norm_topk_prob", False):
                w = w / (w.sum(-1, keepdim=True) + 1e-20)
            w = w * float(getattr(cfg, "routed_scaling_factor", 1.0))
        else:
            raise ValueError(m)
        return idx, w

    # -- hooks ----------------------------------------------------------------------------------
    def _install_hooks(self):
        for li, layer in enumerate(self.layers):
            self._hooks.append(layer.register_forward_pre_hook(self._make_load_hook(li)))
            self._hooks.append(layer.register_forward_hook(self._make_free_hook(li), always_call=True))
            if li in self.moe_pos:
                i = self.moe_pos[li]
                self._hooks.append(layer.get_submodule(NORM).register_forward_pre_hook(self._make_norm_hook(i)))
                self._hooks.append(layer.get_submodule(self.spec["gate"]).register_forward_pre_hook(self._make_gate_hook(i)))
        if self.dtype == torch.bfloat16:
            for name, mod in self.model.named_modules():
                if f"{name}.weight" in self.fp32_weights and type(mod).__name__.endswith("RMSNorm"):
                    self._hooks.append(mod.register_forward_pre_hook(lambda _, args: (args[0].float(),)))
                    self._hooks.append(mod.register_forward_hook(lambda _, args, out: out.to(self.dtype)))

    def _make_load_hook(self, li):
        def hook(mod, args):
            t0 = time.perf_counter()
            prefix = f"model.layers.{li}."
            sd = {k[len(prefix):]: self.store.get(k, self._weight_dtype(k)) for k in self.store.keys_with_prefix(prefix)}
            missing, unexpected = mod.load_state_dict(sd, strict=False, assign=True)
            if missing or unexpected:
                raise RuntimeError(f"layer {li}: missing={missing[:4]} unexpected={unexpected[:4]}")
            still_meta = [n for n, t in list(mod.named_parameters()) + list(mod.named_buffers()) if t.is_meta]
            if still_meta:
                raise RuntimeError(f"layer {li}: tensors left on meta: {still_meta[:4]}")
            t1 = time.perf_counter()
            self.timing["load_s"] += t1 - t0
            self._t_layer = t1
        return hook

    def _make_free_hook(self, li):
        def hook(mod, args, out):
            self.timing["compute_s"] += time.perf_counter() - self._t_layer
            _release_parameters(mod)
            self.store.close()
            if (li + 1) % 4 == 0 or li + 1 == len(self.layers):
                gc.collect()
                trim = _malloc_trim()
                if trim is not None:
                    trim(0)
        return hook

    def _make_norm_hook(self, i):
        def hook(mod, args):
            t0 = time.perf_counter()
            h = args[0].reshape(-1, args[0].shape[-1])
            n = h.shape[0]
            sl = slice(self._off, self._off + n)
            for d in range(0, self.D + 1):
                j = i + d
                if j >= self.L:
                    break
                normalized = _rmsnorm(h, self.norm_w[j], self.eps).to(self.dtype).float()
                logits = normalized @ self.gate_w[j].T
                if d == 0:
                    self._d0_logits = logits
                    continue
                pred = logits.topk(self.m, dim=-1).indices
                self.buf.lookahead[d - 1, i, sl] = pred.numpy().astype(np.int16)
            self.timing["lookahead_s"] += time.perf_counter() - t0
        return hook

    def _make_gate_hook(self, i):
        def hook(mod, args):
            x = args[0].reshape(-1, args[0].shape[-1]).float()
            n = x.shape[0]
            sl = slice(self._off, self._off + n)
            logits = x @ self.gate_w[i].T
            idx, w = self.select(logits)
            self.buf.topk_idx[i, sl] = idx.numpy().astype(np.int16)
            if self.spec["method"] != "deepseek":
                w = w.to(args[0].dtype)
            self.buf.topk_w[i, sl] = w.float().numpy()
            # self-check: reconstructed RMSNorm+gate from the residual stream reproduces the routing
            d0 = self.select(self._d0_logits)[0]
            same = (torch.sort(d0, -1).values == torch.sort(idx, -1).values).all(-1)
            self.buf.d0_agree[0] += int(same.sum())
            self.buf.d0_agree[1] += int(n)
            if self.dtype == torch.bfloat16:
                return (args[0].float(), *args[1:])
        return hook

    # -- driver ---------------------------------------------------------------------------------
    def _new_buffers(self, tokens: int) -> TraceBuffers:
        return TraceBuffers(np.full((self.L, tokens, self.k), -1, np.int16),
                            np.zeros((self.L, tokens, self.k), np.float32),
                            np.full((self.D, self.L, tokens, self.m), -1, np.int16), [0, 0],
                            np.full(tokens, -1, np.int32), np.full(tokens, np.nan, np.float32))

    @torch.inference_mode()
    def route_batch(self, ids: torch.Tensor, attention_mask: torch.Tensor | None = None,
                    position_ids: torch.Tensor | None = None) -> np.ndarray:
        """Capture expert ids as [layer, batch, position, k] without computing logits."""
        self.buf = self._new_buffers(ids.numel())
        self._off = 0
        self.model.model(input_ids=ids, attention_mask=attention_mask,
                         position_ids=position_ids, use_cache=False)
        return self.buf.topk_idx.reshape(self.L, *ids.shape, self.k)

    @torch.inference_mode()
    def trace(self, seqs: list[np.ndarray], batch_seqs: int, compute_logits: bool = True,
              max_batches: int | None = None, progress_every: int = 1) -> tuple[np.ndarray, int]:
        lens = np.array([len(s) for s in seqs])
        assert (lens == lens[0]).all(), "sequences must have equal length (no padding)"
        T = int(lens[0])
        n_batches = (len(seqs) + batch_seqs - 1) // batch_seqs
        if max_batches is not None:
            n_batches = min(n_batches, max_batches)
        used = min(len(seqs), n_batches * batch_seqs)
        N = used * T
        self.buf = self._new_buffers(N)
        base = self.model.model
        t_start = time.perf_counter()
        for b in range(n_batches):
            chunk = seqs[b * batch_seqs:min(used, (b + 1) * batch_seqs)]
            ids = torch.from_numpy(np.stack(chunk))
            self._off = b * batch_seqs * T
            out = base(input_ids=ids, use_cache=False)
            hs = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            if compute_logits:
                self._logits(hs, ids)
            if (b + 1) % progress_every == 0 or b + 1 == n_batches:
                el = time.perf_counter() - t_start
                log(f"  batch {b+1}/{n_batches}: {(b+1)*len(chunk)*T} tok, {el:.0f}s elapsed "
                    f"(load {self.timing['load_s']:.0f}s, compute {self.timing['compute_s']:.0f}s), "
                    f"{(self._off + len(chunk)*T)/el:.1f} tok/s")
        return lens[:used], N

    def _logits(self, hs: torch.Tensor, ids: torch.Tensor, chunk_tokens: int = 1024):
        W = self.model.lm_head.weight
        scale = float(getattr(self.cfg, "logits_scaling", 1.0) or 1.0)
        B, T, H = hs.shape
        flat = hs.reshape(-1, H)
        tgt = torch.cat([ids[:, 1:], torch.full((B, 1), -100, dtype=ids.dtype)], 1).reshape(-1)
        for s in range(0, flat.shape[0], chunk_tokens):
            lg = ((flat[s:s + chunk_tokens].to(W.dtype) @ W.T) / scale).float()
            top1 = lg.argmax(-1)
            t = tgt[s:s + chunk_tokens]
            valid = t >= 0
            lp = torch.log_softmax(lg, -1)
            nll = torch.full((lg.shape[0],), float("nan"))
            nll[valid] = -lp[valid, t[valid]]
            o = self._off + s
            self.buf.top1[o:o + lg.shape[0]] = top1.numpy().astype(np.int32)
            self.buf.nll[o:o + lg.shape[0]] = nll.numpy()

    def close(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self.store.close()


def model_shape_info(cfg, spec, E, k, n_moe_layers) -> dict:
    H = int(cfg.hidden_size)
    inter = int(getattr(cfg, spec["inter"]))
    info = {"hidden_size": H, "expert_intermediate_size": inter, "num_experts": E, "top_k": k,
            "moe_layers": n_moe_layers, "num_hidden_layers": int(cfg.num_hidden_layers),
            "k_over_E": k / E, "vocab_size": int(cfg.vocab_size)}
    if "shared_inter" in spec:
        info["shared_expert_intermediate_size"] = int(getattr(cfg, spec["shared_inter"]))
    if "n_shared" in spec:
        info["n_shared_experts"] = int(getattr(cfg, spec["n_shared"]) or 0)
    return info


def collect(model: str, domains: dict[str, int], seq_len: int, batch_seqs: int, lookahead: int,
            compute_logits: bool, max_batches: int | None, threads: int | None,
            dtype: str = "fp32") -> tuple[RoutingTrace, dict]:
    from transformers import AutoTokenizer
    model_dir, rev = resolve_model_dir(model)
    tok = AutoTokenizer.from_pretrained(model_dir)
    seqs, dom = [], []
    for d, ntok in domains.items():
        s = make_sequences(tok, d, ntok, seq_len)
        seqs += s
        dom += [d] * len(s)
        log(f"corpus {d}: {len(s)} x {seq_len} tokens")
    tracer = LayerStreamingTracer(model_dir, lookahead=lookahead, threads=threads, dtype=dtype)
    log(f"model {model}: arch={tracer.cfg.model_type} moe_layers={tracer.L}/{len(tracer.layers)} "
        f"E={tracer.E} k={tracer.k} threads={torch.get_num_threads()}")
    t0 = time.perf_counter()
    lens, N = tracer.trace(seqs, batch_seqs, compute_logits, max_batches)
    wall = time.perf_counter() - t0
    offs = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    b = tracer.buf
    tr = RoutingTrace(model, tracer.cfg.model_type, tracer.E, tracer.k, tracer.moe_layers, b.topk_idx, offs,
                      dom[:len(lens)], b.topk_w, b.lookahead, b.top1 if compute_logits else None,
                      b.nll if compute_logits else None,
                      meta={"revision": rev, "seq_len": seq_len, "dtype": dtype})
    info = {
        "revision": rev, "arch": tracer.cfg.model_type,
        "shape": model_shape_info(tracer.cfg, tracer.spec, tracer.E, tracer.k, tracer.L),
        "collection": {"tokens": int(N), "wall_s": wall, "tokens_per_s": N / wall,
                       "weight_load_s": tracer.timing["load_s"], "layer_compute_s": tracer.timing["compute_s"],
                       "lookahead_s": tracer.timing["lookahead_s"],
                       "safetensors_bytes_read": int(tracer.store.bytes_read),
                       "threads": torch.get_num_threads(), "batch_seqs": batch_seqs, "seq_len": seq_len,
                       "router_reconstruction_agreement": b.d0_agree[0] / max(b.d0_agree[1], 1)},
        "gate_weights": [w.numpy() for w in tracer.gate_w],
        "tokenizer": tok,
        "seqs": np.stack(seqs[:len(lens)]),
    }
    tracer.close()
    return tr, info


@torch.inference_mode()
def draft_top1(draft: str, seqs_ids: np.ndarray, target_tokenizer, batch: int = 8, threads: int | None = None) -> dict:
    """Run a dense draft model over the same token ids; return argmax predictions + vocab check."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if threads:
        torch.set_num_threads(threads)
    d_dir, rev = resolve_model_dir(draft)
    dtok = AutoTokenizer.from_pretrained(d_dir)
    tv, dv = target_tokenizer.get_vocab(), dtok.get_vocab()
    common = [t for t, i in tv.items() if i < 151643]
    mism = sum(1 for t in common if dv.get(t) != tv[t])
    model = AutoModelForCausalLM.from_pretrained(d_dir, torch_dtype=torch.float32, attn_implementation="sdpa")
    model.eval()
    out = np.full(seqs_ids.size, -1, np.int32)
    prob = np.full(seqs_ids.size, np.nan, np.float32)   # draft's own top-1 probability (its confidence)
    T = seqs_ids.shape[1]
    t0 = time.perf_counter()
    for s in range(0, seqs_ids.shape[0], batch):
        ids = torch.from_numpy(seqs_ids[s:s + batch])
        lg = model(input_ids=ids, use_cache=False).logits
        sl = slice(s * T, (s + ids.shape[0]) * T)
        out[sl] = lg.argmax(-1).reshape(-1).numpy()
        prob[sl] = torch.softmax(lg.float(), -1).amax(-1).reshape(-1).numpy()
    return {"top1": out, "top1_prob": prob, "revision": rev, "vocab_mismatch_tokens": mism,
            "vocab_checked": len(common), "wall_s": time.perf_counter() - t0}
