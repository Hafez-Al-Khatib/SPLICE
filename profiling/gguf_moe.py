#!/usr/bin/env python3
"""Routing traces from a GGUF MoE checkpoint (Gemma-4 family), using the reference transformers modules.

Why: the Gate-1 safetensors checkpoints could not be downloaded, but a natively sparse 26B MoE
(Gemma-4-26B-A4B, 128 experts top-8, Q4_K_M GGUF) is already on disk via Ollama.  This module:
  * reads GGUF (header + memory-mapped tensors) and dequantizes Q4_K / Q5_0 / Q6_K / Q8_0 / F16 / F32
    (transcribed from llama.cpp's ggml-quants.c block layouts),
  * tokenizes with the GGUF's own BPE vocabulary + merges ("▁" whitespace normalization),
  * builds `transformers` Gemma4TextDecoderLayer modules (transformers >= 5.9 with gemma4) and streams
    the 30 layers layer-major (each layer dequantized once, ~3 GB fp32 transient),
  * hooks each router (exact top-k = what the model executes) and its input (for router lookahead),
  * returns a moe_analysis.RoutingTrace, so the whole Phase-1 analysis applies unchanged.

The weights are the *quantized* ones Ollama serves, so the trace reflects routing of the Q4_K_M model
(a deployment-relevant setting; BF16 routing may differ slightly near ties).

Run with a Python that has transformers >= 5.9 (gemma4) + torch, e.g.
  python -B -I profiling/gguf_moe.py selftest  --gguf MODEL.gguf
  python -B -I profiling/gguf_moe.py validate  --gguf MODEL.gguf --reference ref.json
  python -B -I profiling/gguf_moe.py trace     --gguf MODEL.gguf --out trace.npz
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import struct
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# ------------------------------------------------------------------------------------------------
# GGUF reader
# ------------------------------------------------------------------------------------------------
_SC = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
# ggml type -> (name, block elements, bytes per block)
GGML = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 6: ("Q5_0", 32, 22), 8: ("Q8_0", 32, 34), 12: ("Q4_K", 256, 144),
        14: ("Q6_K", 256, 210), 30: ("BF16", 1, 2)}


class GGUF:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        with open(self.path, "rb") as f:
            if f.read(4) != b"GGUF":
                raise ValueError("not a GGUF file")
            self.version, n_t, n_kv = self._rd(f, "<I"), self._rd(f, "<Q"), self._rd(f, "<Q")
            self.kv = {}
            for _ in range(n_kv):
                k = self._str(f)
                self.kv[k] = self._val(f, self._rd(f, "<I"))
            infos = []
            for _ in range(n_t):
                name = self._str(f)
                dims = [self._rd(f, "<Q") for _ in range(self._rd(f, "<I"))]
                gt = self._rd(f, "<I")
                infos.append((name, dims, gt, self._rd(f, "<Q")))
            align = int(self.kv.get("general.alignment", 32))
            self.data_start = (f.tell() + align - 1) // align * align
        self.mm = np.memmap(self.path, dtype=np.uint8, mode="r")
        self.tensors = {}
        for name, dims, gt, off in infos:
            if gt not in GGML:
                self.tensors[name] = (dims, gt, None, None)
                continue
            _, blk, tsz = GGML[gt]
            n = int(np.prod(dims))
            self.tensors[name] = (dims, gt, self.data_start + off, n // blk * tsz)
        self.bytes_read = 0

    @staticmethod
    def _rd(f, fmt):
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

    def _str(self, f):
        return f.read(self._rd(f, "<Q")).decode("utf-8", "replace")

    def _val(self, f, t):
        if t in _SC:
            return self._rd(f, _SC[t])
        if t == 8:
            return self._str(f)
        if t == 9:
            et, n = self._rd(f, "<I"), self._rd(f, "<Q")
            return [self._val(f, et) for _ in range(n)]
        raise ValueError(t)

    def get(self, name: str) -> np.ndarray:
        """Dequantized float32 array, shape = reversed GGUF dims (row-major, PyTorch Linear layout)."""
        dims, gt, off, nb = self.tensors[name]
        if off is None:
            raise NotImplementedError(f"{name}: ggml type {gt} not supported")
        raw = self.mm[off:off + nb]
        self.bytes_read += nb
        n = int(np.prod(dims))
        out = DEQUANT[GGML[gt][0]](np.asarray(raw), n)
        return out.reshape(list(reversed(dims)))

    def get_rows(self, name: str, rows: np.ndarray) -> np.ndarray:
        """Dequantize selected rows of a 2-D tensor (e.g. embedding lookup) without the full matrix."""
        dims, gt, off, nb = self.tensors[name]
        ne0 = dims[0]
        _, blk, tsz = GGML[gt]
        row_bytes = ne0 // blk * tsz
        out = np.empty((len(rows), ne0), np.float32)
        for i, r in enumerate(rows):
            raw = np.asarray(self.mm[off + int(r) * row_bytes: off + (int(r) + 1) * row_bytes])
            out[i] = DEQUANT[GGML[gt][0]](raw, ne0)
        return out


GGML_TYPE_BY_NAME = {v[0]: k for k, v in GGML.items()}


# ------------------------------------------------------------------------------------------------
# Dequantizers (vectorized; block layouts from ggml-quants.c)
# ------------------------------------------------------------------------------------------------
def _f16(b: np.ndarray) -> np.ndarray:
    return b.copy().view(np.float16).astype(np.float32)


def deq_f32(raw, n):
    return raw.view(np.float32)[:n].copy()


def deq_f16(raw, n):
    return raw.view(np.float16)[:n].astype(np.float32)


def deq_bf16(raw, n):
    u = raw.view(np.uint16)[:n].astype(np.uint32) << 16
    return u.view(np.float32)


def deq_q8_0(raw, n):
    b = raw.reshape(-1, 34)
    d = _f16(b[:, 0:2]).reshape(-1, 1)
    q = b[:, 2:].view(np.int8).astype(np.float32)
    return (d * q).reshape(-1)[:n]


def deq_q5_0(raw, n):
    b = raw.reshape(-1, 22)
    d = _f16(b[:, 0:2]).reshape(-1, 1)
    qh = b[:, 2:6].copy().view(np.uint32).reshape(-1, 1)
    qs = b[:, 6:22]
    j = np.arange(16, dtype=np.uint32)
    lo = (qs & 0x0F).astype(np.int32) | ((((qh >> j) & 1) << 4).astype(np.int32))
    hi = (qs >> 4).astype(np.int32) | ((((qh >> (j + 16)) & 1) << 4).astype(np.int32))
    y = np.concatenate([lo, hi], axis=1).astype(np.float32) - 16.0
    return (y * d).reshape(-1)[:n]


def _scale_min_k4(sc: np.ndarray):
    """sc: [nb, 12] uint8 -> (scales [nb, 8], mins [nb, 8])"""
    s = np.empty((sc.shape[0], 8), np.float32)
    m = np.empty((sc.shape[0], 8), np.float32)
    for j in range(8):
        if j < 4:
            s[:, j] = sc[:, j] & 63
            m[:, j] = sc[:, j + 4] & 63
        else:
            s[:, j] = (sc[:, j + 4] & 0x0F) | ((sc[:, j - 4] >> 6) << 4)
            m[:, j] = (sc[:, j + 4] >> 4) | ((sc[:, j] >> 6) << 4)
    return s, m


def deq_q4_k(raw, n):
    b = raw.reshape(-1, 144)
    d = _f16(b[:, 0:2]).reshape(-1, 1)
    dmin = _f16(b[:, 2:4]).reshape(-1, 1)
    s, m = _scale_min_k4(b[:, 4:16])
    qs = b[:, 16:144].reshape(-1, 4, 32)
    lo = (qs & 0x0F).astype(np.float32)          # sub-block 2c
    hi = (qs >> 4).astype(np.float32)            # sub-block 2c+1
    q = np.stack([lo, hi], axis=2).reshape(-1, 8, 32)   # [nb, 8 sub-blocks, 32]
    y = (d * s)[:, :, None] * q - (dmin * m)[:, :, None]
    return y.reshape(-1)[:n]


def deq_q6_k(raw, n):
    b = raw.reshape(-1, 210)
    ql = b[:, 0:128].reshape(-1, 2, 64)
    qh = b[:, 128:192].reshape(-1, 2, 32)
    sc = b[:, 192:208].copy().view(np.int8).astype(np.float32).reshape(-1, 2, 8)
    d = _f16(b[:, 208:210]).reshape(-1, 1, 1)
    l = np.arange(32)
    q1 = ((ql[:, :, l] & 0xF) | (((qh[:, :, l] >> 0) & 3) << 4)).astype(np.float32) - 32
    q2 = ((ql[:, :, l + 32] & 0xF) | (((qh[:, :, l] >> 2) & 3) << 4)).astype(np.float32) - 32
    q3 = ((ql[:, :, l] >> 4) | (((qh[:, :, l] >> 4) & 3) << 4)).astype(np.float32) - 32
    q4 = ((ql[:, :, l + 32] >> 4) | (((qh[:, :, l] >> 6) & 3) << 4)).astype(np.float32) - 32
    isx = l // 16  # 0 for l<16, 1 otherwise
    y = np.empty((b.shape[0], 2, 128), np.float32)
    y[:, :, 0:32] = q1 * sc[:, :, isx + 0] * d
    y[:, :, 32:64] = q2 * sc[:, :, isx + 2] * d
    y[:, :, 64:96] = q3 * sc[:, :, isx + 4] * d
    y[:, :, 96:128] = q4 * sc[:, :, isx + 6] * d
    return y.reshape(-1)[:n]


DEQUANT = {"F32": deq_f32, "F16": deq_f16, "BF16": deq_bf16, "Q8_0": deq_q8_0, "Q5_0": deq_q5_0,
           "Q4_K": deq_q4_k, "Q6_K": deq_q6_k}


# ------------------------------------------------------------------------------------------------
# Tokenizer: BPE over the GGUF vocabulary/merges with SentencePiece-style "▁" whitespace
# ------------------------------------------------------------------------------------------------
class GGUFTokenizer:
    def __init__(self, g: GGUF):
        toks = g.kv["tokenizer.ggml.tokens"]
        self.tokens = toks
        self.id = {t: i for i, t in enumerate(toks)}
        types = g.kv.get("tokenizer.ggml.token_type", [1] * len(toks))
        # control/user-defined tokens written literally in text (e.g. <bos>, <|turn>) are matched first
        self.specials = sorted([t for t, ty in zip(toks, types) if ty in (3, 4) and t.startswith("<") and len(t) > 2],
                               key=len, reverse=True)
        self.rank = {}
        for r, m in enumerate(g.kv["tokenizer.ggml.merges"]):
            a, _, b = m.partition(" ")
            self.rank[(a, b)] = r
        self.bos = int(g.kv.get("tokenizer.ggml.bos_token_id", 2))
        self.byte_tok = {i: self.id.get(f"<0x{i:02X}>") for i in range(256)}

    def _bpe(self, text: str) -> list[int]:
        if not text:
            return []
        syms = []
        for ch in text:
            if ch in self.id:
                syms.append(ch)
            else:
                syms.extend(f"<0x{bt:02X}>" for bt in ch.encode("utf-8"))
        # linked list + heap of candidate merges
        n = len(syms)
        prev = list(range(-1, n - 1))
        nxt = list(range(1, n + 1))
        nxt[-1] = -1
        alive = [True] * n
        heap = []
        for i in range(n - 1):
            r = self.rank.get((syms[i], syms[i + 1]))
            if r is not None:
                heap.append((r, i, syms[i], syms[i + 1]))
        heapq.heapify(heap)
        while heap:
            r, i, a, b = heapq.heappop(heap)
            j = nxt[i] if alive[i] else -1
            if j == -1 or not alive[i] or syms[i] != a or syms[j] != b:
                continue
            syms[i] = a + b
            alive[j] = False
            nxt[i] = nxt[j]
            if nxt[j] != -1:
                prev[nxt[j]] = i
            p = prev[i]
            if p != -1:
                rp = self.rank.get((syms[p], syms[i]))
                if rp is not None:
                    heapq.heappush(heap, (rp, p, syms[p], syms[i]))
            q = nxt[i]
            if q != -1:
                rq = self.rank.get((syms[i], syms[q]))
                if rq is not None:
                    heapq.heappush(heap, (rq, i, syms[i], syms[q]))
        out = []
        for i in range(n):
            if alive[i]:
                s = syms[i]
                if s in self.id:
                    out.append(self.id[s])
                else:  # fall back to bytes of the symbol
                    out.extend(self.byte_tok[bt] for bt in s.replace("▁", " ").encode("utf-8"))
        return out

    def encode(self, text: str, max_chunk: int = 2000) -> list[int]:
        ids: list[int] = []
        i = 0
        buf = []
        while i < len(text):
            hit = next((s for s in self.specials if text.startswith(s, i)), None) if text[i] == "<" else None
            if hit:
                ids.extend(self._encode_plain("".join(buf), max_chunk))
                buf = []
                ids.append(self.id[hit])
                i += len(hit)
            else:
                buf.append(text[i])
                i += 1
        ids.extend(self._encode_plain("".join(buf), max_chunk))
        return ids

    def _encode_plain(self, text: str, max_chunk: int) -> list[int]:
        import re
        text = text.replace(" ", "▁")
        out = []
        # BPE newline runs and text runs separately (bounds cost on long corpora; "\n\n" still merges)
        for piece in re.split(r"(\n+)", text):
            for s in range(0, len(piece), max_chunk):
                out.extend(self._bpe(piece[s:s + max_chunk]))
        return out

    def decode(self, ids) -> str:
        out = bytearray()
        for i in ids:
            t = self.tokens[i]
            if t.startswith("<0x") and t.endswith(">") and len(t) == 6:
                out.append(int(t[3:5], 16))
            else:
                out.extend(t.replace("▁", " ").encode("utf-8"))
        return out.decode("utf-8", "replace")


# ------------------------------------------------------------------------------------------------
# Gemma-4 config + layer streaming (requires transformers with models.gemma4)
# ------------------------------------------------------------------------------------------------
def gemma4_config(g: GGUF):
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
    kv = g.kv
    a = "gemma4"
    swa = [bool(x) for x in kv[f"{a}.attention.sliding_window_pattern"]]
    kvh = kv[f"{a}.attention.head_count_kv"]
    glob = [i for i, s in enumerate(swa) if not s]
    loc = [i for i, s in enumerate(swa) if s]
    has_v_global = f"blk.{glob[0]}.attn_v.weight" in g.tensors if glob else True
    rope_freqs = g.get("rope_freqs.weight") if "rope_freqs.weight" in g.tensors else None
    rotated = int(np.sum(np.abs(rope_freqs - 1.0) < 1e-3)) if rope_freqs is not None else None
    gdim = int(kv[f"{a}.attention.key_length"])
    partial = (2 * rotated / gdim) if rotated else 0.25
    cfg = Gemma4TextConfig(
        vocab_size=len(kv["tokenizer.ggml.tokens"]), hidden_size=int(kv[f"{a}.embedding_length"]),
        intermediate_size=int(kv[f"{a}.feed_forward_length"]), num_hidden_layers=int(kv[f"{a}.block_count"]),
        num_attention_heads=int(kv[f"{a}.attention.head_count"]), num_key_value_heads=int(kvh[loc[0]]),
        head_dim=int(kv[f"{a}.attention.key_length_swa"]), global_head_dim=gdim,
        num_global_key_value_heads=int(kvh[glob[0]]) if glob else None, attention_k_eq_v=not has_v_global,
        hidden_activation="gelu_pytorch_tanh", max_position_embeddings=int(kv[f"{a}.context_length"]),
        rms_norm_eps=float(kv[f"{a}.attention.layer_norm_rms_epsilon"]),
        sliding_window=int(kv[f"{a}.attention.sliding_window"]),
        layer_types=["sliding_attention" if s else "full_attention" for s in swa],
        final_logit_softcapping=float(kv.get(f"{a}.final_logit_softcapping", 0.0)) or None,
        hidden_size_per_layer_input=int(kv.get(f"{a}.embedding_length_per_layer_input", 0)) or 0,
        num_kv_shared_layers=int(kv.get(f"{a}.attention.shared_kv_layers", 0)),
        enable_moe_block=True, num_experts=int(kv[f"{a}.expert_count"]), top_k_experts=int(kv[f"{a}.expert_used_count"]),
        moe_intermediate_size=int(kv[f"{a}.expert_feed_forward_length"]), tie_word_embeddings=True,
        rope_parameters={"sliding_attention": {"rope_type": "default", "rope_theta": float(kv[f"{a}.rope.freq_base_swa"])},
                         "full_attention": {"rope_type": "proportional", "partial_rotary_factor": partial,
                                            "rope_theta": float(kv[f"{a}.rope.freq_base"])}},
    )
    cfg._attn_implementation = "sdpa"
    if hasattr(cfg, "_experts_implementation"):
        cfg._experts_implementation = "eager"
    return cfg, {"rope_freqs_rotated_pairs": rotated, "partial_rotary_factor": partial, "global_v_proj": has_v_global}


LAYER_MAP = {  # GGUF suffix -> HF Gemma4TextDecoderLayer parameter
    "attn_norm.weight": "input_layernorm.weight",
    "attn_q.weight": "self_attn.q_proj.weight", "attn_k.weight": "self_attn.k_proj.weight",
    "attn_v.weight": "self_attn.v_proj.weight", "attn_output.weight": "self_attn.o_proj.weight",
    "attn_q_norm.weight": "self_attn.q_norm.weight", "attn_k_norm.weight": "self_attn.k_norm.weight",
    "post_attention_norm.weight": "post_attention_layernorm.weight",
    "ffn_norm.weight": "pre_feedforward_layernorm.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight", "ffn_up.weight": "mlp.up_proj.weight", "ffn_down.weight": "mlp.down_proj.weight",
    "post_ffw_norm_1.weight": "post_feedforward_layernorm_1.weight",
    "pre_ffw_norm_2.weight": "pre_feedforward_layernorm_2.weight",
    "post_ffw_norm_2.weight": "post_feedforward_layernorm_2.weight",
    "post_ffw_norm.weight": "post_feedforward_layernorm.weight",
    "ffn_gate_inp.weight": "router.proj.weight", "ffn_gate_inp.scale": "router.scale",
    "ffn_down_exps.scale": "router.per_expert_scale",
    "ffn_gate_up_exps.weight": "experts.gate_up_proj", "ffn_down_exps.weight": "experts.down_proj",
    "layer_output_scale.weight": "layer_scalar",
}


def fake_quant_lastdim(w: np.ndarray, bits: int, group: int = 64) -> np.ndarray:
    """Asymmetric min-max fake quantization in groups of `group` along the last dim (naive uniform INTb;
    a pessimistic stand-in for importance-weighted formats such as IQ2_XXS)."""
    shp = w.shape
    g = w.reshape(-1, group)
    mn, mx = g.min(1, keepdims=True), g.max(1, keepdims=True)
    scale = np.maximum(mx - mn, 1e-12) / (2 ** bits - 1)
    q = np.rint((g - mn) / scale)
    return (q * scale + mn).astype(np.float32).reshape(shp)


class Gemma4Streamer:
    def __init__(self, g: GGUF, device: str = "cpu", lookahead: int = 3, threads: int | None = None,
                 expert_bits: int = 0, hot_sets: np.ndarray | None = None, quant_group: int = 64):
        import torch
        from transformers.models.gemma4 import modeling_gemma4 as mg
        if threads:
            torch.set_num_threads(threads)
        self.torch, self.mg, self.g, self.device = torch, mg, g, device
        self.cfg, self.cfg_notes = gemma4_config(g)
        self.L = self.cfg.num_hidden_layers
        self.E, self.k, self.H = self.cfg.num_experts, self.cfg.top_k_experts, self.cfg.hidden_size
        self.rot = mg.Gemma4TextRotaryEmbedding(self.cfg)
        self.D, self.m = lookahead, 2 * self.k
        # router weights of every layer (tiny) for lookahead
        self.r_proj = [torch.from_numpy(g.get(f"blk.{l}.ffn_gate_inp.weight")) for l in range(self.L)]
        self.r_scale = [torch.from_numpy(g.get(f"blk.{l}.ffn_gate_inp.scale")) for l in range(self.L)]
        self.eps = self.cfg.rms_norm_eps
        self.timing = {"dequant_s": 0.0, "compute_s": 0.0}
        # A5 preview: fake-quantize routed experts not in the (static) hot set to `expert_bits`
        self.expert_bits, self.hot_sets, self.quant_group = expert_bits, hot_sets, quant_group

    def build_layer(self, l: int):
        torch = self.torch
        t0 = time.perf_counter()
        with torch.device("meta"):
            layer = self.mg.Gemma4TextDecoderLayer(self.cfg, l)
        sd = {}
        for suf, hf in LAYER_MAP.items():
            name = f"blk.{l}.{suf}"
            if name in self.g.tensors:
                arr = self.g.get(name)
                if hf == "layer_scalar":
                    arr = arr.reshape(1)
                if self.expert_bits and hf in ("experts.gate_up_proj", "experts.down_proj"):
                    cold = np.ones(arr.shape[0], bool) if self.hot_sets is None else ~self.hot_sets[l]
                    arr[cold] = fake_quant_lastdim(arr[cold], self.expert_bits, self.quant_group)
                sd[hf] = torch.from_numpy(np.ascontiguousarray(arr))
        missing, unexpected = layer.load_state_dict(sd, strict=False, assign=True)
        still_meta = [n for n, t in list(layer.named_parameters()) + list(layer.named_buffers()) if t.is_meta]
        if still_meta or unexpected:
            raise RuntimeError(f"layer {l}: unloaded {still_meta[:6]} unexpected {unexpected[:6]}")
        layer = layer.to(self.device).eval()
        self.timing["dequant_s"] += time.perf_counter() - t0
        return layer

    def _router_logits(self, x, l):
        torch = self.torch
        xf = x.float()
        xn = xf * torch.pow(xf.pow(2).mean(-1, keepdim=True) + self.eps, -0.5)
        xn = xn * self.r_scale[l].to(x.device) * (self.H ** -0.5)
        return xn @ self.r_proj[l].to(x.device).T

    def embed(self, ids: np.ndarray):
        uniq, inv = np.unique(ids, return_inverse=True)
        rows = self.g.get_rows("token_embd.weight", uniq) * math.sqrt(self.H)
        return self.torch.from_numpy(rows[inv.reshape(ids.shape)])

    def run(self, seqs: np.ndarray, batch: int = 8, logits_for: np.ndarray | None = None, progress=print):
        """seqs: [S, T] token ids (equal length). Returns dict with routing buffers (+ optional logits stats)."""
        torch = self.torch
        S, T = seqs.shape
        N = S * T
        topk = np.full((self.L, N, self.k), -1, np.int16)
        topw = np.zeros((self.L, N, self.k), np.float32)
        look = np.full((self.D, self.L, N, self.m), -1, np.int16)
        d0 = [0, 0]
        h = self.embed(seqs).reshape(S, T, self.H)
        pos = torch.arange(T)[None]
        dummy = torch.zeros(1, T, self.H)
        pe = {lt: tuple(t.to(self.device) for t in self.rot(dummy, pos, layer_type=lt))
              for lt in ("sliding_attention", "full_attention")}
        state = {}

        def pre(mod, args):
            state["x"] = args[0]

        def post(mod, args, out):
            state["idx"], state["w"] = out[2], out[1]

        t_start = time.perf_counter()
        with torch.inference_mode():
            for l in range(self.L):
                layer = self.build_layer(l)
                hk1 = layer.router.register_forward_pre_hook(pre)
                hk2 = layer.router.register_forward_hook(post)
                t0 = time.perf_counter()
                for b in range(0, S, batch):
                    hb = h[b:b + batch].to(self.device)
                    out = layer(hb, per_layer_input=None, shared_kv_states={}, position_embeddings=pe[self.cfg.layer_types[l]],
                                attention_mask=None, position_ids=pos.to(self.device))
                    h[b:b + batch] = (out[0] if isinstance(out, tuple) else out).to("cpu")
                    sl = slice(b * T, min(S, b + batch) * T)
                    idx = state["idx"].to("cpu")
                    topk[l, sl] = idx.numpy().astype(np.int16)
                    topw[l, sl] = state["w"].float().to("cpu").numpy()
                    x = state["x"]
                    for d in range(0, self.D + 1):
                        j = l + d
                        if j >= self.L:
                            break
                        lg = self._router_logits(x, j)
                        if d == 0:
                            same = (torch.sort(lg.topk(self.k, -1).indices.to("cpu"), -1).values ==
                                    torch.sort(idx, -1).values).all(-1)
                            d0[0] += int(same.sum()); d0[1] += int(same.numel())
                        else:
                            look[d - 1, l, sl] = lg.topk(self.m, -1).indices.to("cpu").numpy().astype(np.int16)
                self.timing["compute_s"] += time.perf_counter() - t0
                hk1.remove(); hk2.remove()
                del layer
                progress(f"  layer {l + 1}/{self.L} done ({time.perf_counter() - t_start:.0f}s; dequant {self.timing['dequant_s']:.0f}s)")
            res = {"topk": topk, "topw": topw, "look": look, "d0": d0[0] / max(d0[1], 1)}
            res.update(self._final(h, seqs))
        return res

    def logprobs_multi(self, seqs: list[list[int]]):
        """Variable-length sequences in ONE layer-major pass: per-position argmax and log-prob of the next
        token (validation). Each layer is dequantized once for all sequences."""
        torch = self.torch
        hs = [self.embed(np.array([s], np.int64)) for s in seqs]
        pes = {}
        with torch.inference_mode():
            for l in range(self.L):
                layer = self.build_layer(l)
                lt = self.cfg.layer_types[l]
                for i, s in enumerate(seqs):
                    T = len(s)
                    if (lt, T) not in pes:
                        pos = torch.arange(T)[None]
                        pes[(lt, T)] = tuple(t.to(self.device) for t in self.rot(torch.zeros(1, T, self.H), pos, layer_type=lt))
                    out = layer(hs[i].to(self.device), per_layer_input=None, shared_kv_states={}, position_embeddings=pes[(lt, T)],
                                attention_mask=None, position_ids=torch.arange(T)[None].to(self.device))
                    hs[i] = (out[0] if isinstance(out, tuple) else out).to("cpu")
                del layer
        res = []
        for i, s in enumerate(seqs):
            r = self._final(hs[i], np.array([s], np.int64))
            res.append(r)
        return res

    def _final(self, h, seqs, chunk: int = 512):
        """Final norm + tied lm_head (+ softcap): per-token argmax and NLL of the next token."""
        torch = self.torch
        S, T = seqs.shape
        w = torch.from_numpy(self.g.get("output_norm.weight"))
        if getattr(self, "_emb", None) is None:
            self._emb = torch.from_numpy(self.g.get("token_embd.weight"))  # [V, H] fp32 (~3 GB), cached
        emb = self._emb
        cap = self.cfg.final_logit_softcapping
        flat = h.reshape(-1, self.H)
        top1 = np.empty(S * T, np.int32)
        nll = np.full(S * T, np.nan, np.float32)
        tgt = np.concatenate([seqs[:, 1:], np.full((S, 1), -1)], 1).reshape(-1)
        for s in range(0, flat.shape[0], chunk):
            x = flat[s:s + chunk].float()
            x = x * torch.pow(x.pow(2).mean(-1, keepdim=True) + self.eps, -0.5) * w
            lg = x @ emb.T
            if cap:
                lg = torch.tanh(lg / cap) * cap
            top1[s:s + len(lg)] = lg.argmax(-1).numpy()
            t = torch.from_numpy(tgt[s:s + len(lg)])
            ok = t >= 0
            lp = torch.log_softmax(lg, -1)
            v = torch.full((len(lg),), float("nan"))
            v[ok] = -lp[ok, t[ok]]
            nll[s:s + len(lg)] = v.numpy()
        return {"top1": top1, "nll": nll}


# ------------------------------------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------------------------------------
def cmd_selftest(args):
    g = GGUF(args.gguf)
    tk = GGUFTokenizer(g)
    print(f"GGUF v{g.version}: {len(g.tensors)} tensors, arch={g.kv.get('general.architecture')}, data_start={g.data_start}")
    for name in ("blk.0.attn_norm.weight", "blk.0.ffn_gate_inp.scale", "blk.0.ffn_down_exps.scale", "blk.0.layer_output_scale.weight",
                 "rope_freqs.weight", "blk.0.attn_q.weight", "blk.0.attn_v.weight", "blk.0.ffn_down.weight"):
        t0 = time.perf_counter()
        a = g.get(name)
        print(f"  {name:36s} {str(a.shape):18s} {GGML[g.tensors[name][1]][0]:5s} mean {a.mean():+.4f} std {a.std():.4f} "
              f"min {a.min():+.3f} max {a.max():+.3f} ({time.perf_counter()-t0:.2f}s)")
    rf = g.get("rope_freqs.weight")
    print("  rope_freqs: first", rf[:4], "unique (rounded)", np.unique(np.round(rf, 3))[:6], "n==1:", int((np.abs(rf - 1) < 1e-3).sum()))
    q5 = [n for n, v in g.tensors.items() if v[1] == 6][:2]
    for name in q5:
        a = g.get(name)
        print(f"  {name:36s} {str(a.shape):18s} Q5_0  mean {a.mean():+.5f} std {a.std():.4f}")
    t0 = time.perf_counter()
    a = g.get("blk.0.ffn_gate_up_exps.weight")
    print(f"  blk.0.ffn_gate_up_exps.weight {a.shape} std {a.std():.4f} ({time.perf_counter()-t0:.1f}s)")
    e = g.get_rows("token_embd.weight", np.array([2, 1000, 236761]))
    print("  embedding rows (Q6_K) norms:", np.linalg.norm(e, axis=1))
    for text in ("<bos><|turn>user\nWhat is the capital of France? Answer in one word.<turn|>\n<|turn>model\n",
                 "The quick brown fox jumps over the lazy dog."):
        ids = tk.encode(text)
        print(f"  tokenize {text[:40]!r}... -> {len(ids)} ids: {ids[:24]}")
        print(f"    decode: {tk.decode(ids)!r}")
    cfg, notes = gemma4_config(g)
    print("  config notes:", notes)
    return 0


CHAT = "<bos><|turn>user\n{q}<turn|>\n<|turn>model\n"
REF_PROMPTS = ["What is the capital of France? Answer in one word.",
               "List the three primary colors of light.",
               "Write a Python function that returns the square of a number.",
               "Explain in one sentence what a CPU cache does."]


def cmd_reference(args):
    """Greedy continuations + per-token log-probs from the local Ollama server (raw mode, our exact text)."""
    import urllib.request
    g = GGUF(args.gguf)
    tk = GGUFTokenizer(g)
    cases = []
    for q in REF_PROMPTS:
        text = CHAT.format(q=q)
        body = {"model": args.model, "prompt": text, "raw": True, "stream": False, "think": False, "keep_alive": "5m",
                "logprobs": True, "options": {"temperature": 0, "seed": 0, "num_predict": args.num_predict}}
        req = urllib.request.Request("http://127.0.0.1:11434/api/generate", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=900) as r:
            out = json.loads(r.read().decode())
        cases.append({"prompt": q, "prompt_text": text, "prompt_ids_ours": tk.encode(text),
                      "prompt_eval_count": out.get("prompt_eval_count"), "response": out.get("response"),
                      "logprobs": [{"token": t["token"], "logprob": t["logprob"], "bytes": t.get("bytes")}
                                   for t in out.get("logprobs") or []]})
        print(f"{q!r}: ollama prompt tokens {out.get('prompt_eval_count')} vs ours {len(cases[-1]['prompt_ids_ours'])}; "
              f"response {out.get('response')!r}", flush=True)
    req = urllib.request.Request("http://127.0.0.1:11434/api/generate",
                                 data=json.dumps({"model": args.model, "keep_alive": 0}).encode(),
                                 headers={"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=120).read()  # unload: free RAM for our engine
    Path(args.out).write_text(json.dumps({"model": args.model, "cases": cases}, indent=1, ensure_ascii=False))
    return 0


def _token_ids_from_logprobs(tk: GGUFTokenizer, lps: list[dict]) -> list[int] | None:
    ids = []
    for t in lps:
        s = t["token"].replace(" ", "▁")
        if s in tk.id:
            ids.append(tk.id[s])
        else:
            b = bytes(t.get("bytes") or s.encode("utf-8"))
            ids.extend(tk.byte_tok[x] for x in b)
    return ids


def cmd_validate(args):
    """Teacher-force Ollama's greedy continuations through our model; compare argmax and log-probs."""
    g = GGUF(args.gguf)
    tk = GGUFTokenizer(g)
    ref = json.loads(Path(args.reference).read_text())
    st = Gemma4Streamer(g, device=args.device, lookahead=1, threads=args.threads)
    seqs, metas = [], []
    for case in ref["cases"]:
        p_ids = case["prompt_ids_ours"]
        gen = _token_ids_from_logprobs(tk, case["logprobs"])
        ref_lp = [t["logprob"] for t in case["logprobs"]]
        # Ollama omits control tokens from `response`/`logprobs`. Gemma-4 opens an (empty) thinking
        # channel: <|channel> thought \n <channel|> answer...  -> re-insert the two hidden tokens.
        if case["response"].startswith("thought\n") and "<|channel>" in tk.id:
            k = next(i for i in range(1, len(gen) + 1) if tk.decode(gen[:i]) == "thought\n")
            gen = [tk.id["<|channel>"]] + gen[:k] + [tk.id["<channel|>"]] + gen[k:]
            ref_lp = [None] + ref_lp[:k] + [None] + ref_lp[k:]
        case["_ref_lp"] = ref_lp
        seqs.append(p_ids + gen)
        metas.append((case, len(p_ids)))
    t0 = time.perf_counter()
    outs = st.logprobs_multi(seqs)
    report = []
    for (case, T0), ids, r in zip(metas, seqs, outs):
        ours = r["top1"][T0 - 1:len(ids) - 1]
        theirs = np.array(ids[T0:])
        agree = float((ours == theirs).mean()) if len(theirs) else float("nan")
        our_lp = -r["nll"][T0 - 1:len(ids) - 1]
        pairs = [(o, rf) for o, rf in zip(our_lp, case["_ref_lp"]) if rf is not None]
        lp_mae = float(np.mean([abs(o - rf) for o, rf in pairs])) if pairs else float("nan")
        row = {"prompt": case["prompt"], "prompt_tokens_ours": T0, "prompt_tokens_ollama": case.get("prompt_eval_count"),
               "gen_tokens": len(theirs), "argmax_agreement": agree, "logprob_mae_nats": lp_mae,
               "ours_greedy_text": tk.decode(ours.tolist()), "ollama_text": case["response"]}
        report.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    summary = {"cases": report, "config_notes": st.cfg_notes, "wall_s": time.perf_counter() - t0,
               "mean_argmax_agreement": float(np.mean([r["argmax_agreement"] for r in report])),
               "mean_logprob_mae_nats": float(np.mean([r["logprob_mae_nats"] for r in report]))}
    Path(args.out).write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps({k: summary[k] for k in ("mean_argmax_agreement", "mean_logprob_mae_nats", "wall_s")}))
    return 0


def _local_parquet(repo: str, rel_glob: str):
    """Read a parquet file from the local HF cache only (no network)."""
    import pyarrow.parquet as pq
    from huggingface_hub.constants import HF_HUB_CACHE
    hits = sorted((Path(HF_HUB_CACHE) / ("datasets--" + repo.replace("/", "--")) / "snapshots").glob(rel_glob))
    if not hits:
        raise FileNotFoundError(f"{repo}/{rel_glob} not in local HF cache")
    return pq.read_table(hits[-1]).to_pydict()


def _chat_calibration_docs() -> list[str]:
    """General-purpose chat calibration mix (science / general knowledge / biomedical QA), disjoint from the
    evaluation domains (prose, math, code). Round-robin interleaved so every window mixes sources."""
    turn = CHAT + "<|channel>thought\n<channel|>{a}<turn|>\n"
    sciq = _local_parquet("sciq", "*/data/train-*.parquet")
    tqa = _local_parquet("truthfulqa/truthful_qa", "*/generation/validation-*.parquet")
    pmq = _local_parquet("qiaojin/PubMedQA", "*/pqa_labeled/train-*.parquet")
    a = [turn.format(q=q, a=(c[:1].upper() + c[1:] + ". " + s).strip()) for q, c, s in
         zip(sciq["question"], sciq["correct_answer"], sciq["support"]) if s]
    b = [turn.format(q=q, a=ans) for q, ans in zip(tqa["question"], tqa["best_answer"])]
    c = [turn.format(q=q, a=ans) for q, ans in zip(pmq["question"], pmq["long_answer"])]
    out = []
    for i in range(max(len(a), len(b), len(c))):
        for src in (a, b, c):
            if i < len(src):
                out.append(src[i])
    return out


def _corpus_docs(domain: str) -> list[str]:
    """Raw documents per domain from the cached parquet files (see fetch_assets.DATASETS)."""
    import pyarrow.parquet as pq
    import fetch_assets
    if domain == "chatcalib":
        return _chat_calibration_docs()
    short = {"calib": "wikitext2_train", "wikitext2": "wikitext2", "gsm8k": "gsm8k", "humaneval": "humaneval"}[domain]
    tab = pq.read_table(fetch_assets.dataset_path(short)).to_pydict()
    if domain in ("calib", "wikitext2"):
        return ["\n\n".join(tab["text"])[:400_000]]
    turn = CHAT + "<|channel>thought\n<channel|>{a}<turn|>\n"   # Gemma-4 chat format with an empty thinking channel
    if domain == "gsm8k":
        return [turn.format(q=q, a=a) for q, a in zip(tab["question"], tab["answer"])]
    return [turn.format(q="Complete this Python function.\n\n```python\n" + p + "```",
                        a="```python\n" + p + s + "```") for p, s in zip(tab["prompt"], tab["canonical_solution"])]


def cmd_tokens(args):
    """Fixed-length token windows per domain: <bos> + (T-1) tokens, no padding."""
    g = GGUF(args.gguf)
    tk = GGUFTokenizer(g)
    plan = {"calib": args.calib_tokens, "wikitext2": args.eval_tokens, "gsm8k": args.eval_tokens, "humaneval": args.eval_tokens}
    if args.only_calib:
        plan = {"calib": args.calib_tokens}
    seqs, doms = [], []
    T = args.seq_len
    for dom, ntok in plan.items():
        n_seq = max(1, ntok // T)
        stream: list[int] = []
        source = "chatcalib" if (dom == "calib" and args.calib_source == "chat") else dom
        for doc in _corpus_docs(source):
            ids = tk.encode(doc)
            stream.extend(ids[1:] if ids and ids[0] == tk.bos else ids)  # chat docs start with <bos>
            if len(stream) >= n_seq * (T - 1):
                break
        got = 0
        for i in range(n_seq):
            chunk = stream[i * (T - 1):(i + 1) * (T - 1)]
            if len(chunk) < T - 1:
                break
            seqs.append([tk.bos] + chunk)
            doms.append(dom)
            got += 1
        print(f"{dom}: {got} x {T} tokens", flush=True)
    np.savez_compressed(args.out, seqs=np.array(seqs, np.int32), domains=np.array(doms))
    return 0


def cmd_trace(args):
    from moe_analysis import RoutingTrace
    g = GGUF(args.gguf)
    data = np.load(args.tokens)
    seqs, dom = data["seqs"], [str(x) for x in data["domains"]]
    if args.domains:
        keep = [i for i, d in enumerate(dom) if d in args.domains.split(",")]
        seqs, dom = seqs[keep], [dom[i] for i in keep]
    if args.max_seqs:
        seqs, dom = seqs[: args.max_seqs], dom[: args.max_seqs]
    hot = None
    if args.expert_bits and args.hot_trace and args.hot_frac > 0:
        ht = RoutingTrace.load(Path(args.hot_trace)).select(["calib"])
        import moe_analysis as ma
        hot = ma.static_hot_sets(ma.expert_counts(ht.topk_idx, ht.num_experts),
                                 ma.capacity_from_fraction(args.hot_frac, ht.num_experts))
    st = Gemma4Streamer(g, device=args.device, lookahead=args.lookahead, threads=args.threads,
                        expert_bits=args.expert_bits, hot_sets=hot, quant_group=args.quant_group)
    t0 = time.perf_counter()
    r = st.run(seqs.astype(np.int64), batch=args.batch, progress=lambda m: print(m, flush=True))
    wall = time.perf_counter() - t0
    S, T = seqs.shape
    import platform
    import torch
    import transformers
    tr = RoutingTrace(f"gemma4-26b-a4b-gguf:{g.path.name[:19]}", "gemma4", st.E, st.k, list(range(st.L)), r["topk"],
                      np.arange(0, S * T + 1, T, dtype=np.int64), dom, r["topw"], r["look"], r["top1"], r["nll"],
                      meta={"source": "gguf Q4_K_M via transformers Gemma4 modules", "seq_len": int(T),
                            "router_reconstruction_agreement": r["d0"], "wall_s": wall, "timing": st.timing,
                            "gguf_bytes_read": int(g.bytes_read), "device": args.device, "config_notes": st.cfg_notes,
                            "expert_fakequant": {"bits": args.expert_bits, "group": args.quant_group,
                                                 "hot_frac_kept_as_shipped": args.hot_frac if hot is not None else 0.0},
                            "trace_env": {"python": platform.python_version(), "torch": torch.__version__,
                                          "transformers": transformers.__version__, "numpy": np.__version__}})
    tr.save(Path(args.out))
    print(json.dumps({"tokens": S * T, "wall_s": wall, "tok_per_s": S * T / wall, "router_d0": r["d0"],
                      "ppl_all": float(np.exp(np.nanmean(r["nll"]))), "timing": st.timing}))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("selftest", "reference", "validate", "tokens", "trace"):
        p = sub.add_parser(name)
        p.add_argument("--gguf", required=True)
        p.add_argument("--device", default="cpu")
        p.add_argument("--threads", type=int, default=None)
        if name == "tokens":
            p.add_argument("--out", required=True)
            p.add_argument("--seq-len", type=int, default=512)
            p.add_argument("--calib-tokens", type=int, default=16384)
            p.add_argument("--eval-tokens", type=int, default=8192)
            p.add_argument("--calib-source", choices=("wikitext", "chat"), default="chat",
                           help="chat = SciQ/TruthfulQA/PubMedQA chat mix (instruction-tuned models collapse on raw text)")
            p.add_argument("--only-calib", action="store_true")
        if name == "reference":
            p.add_argument("--model", default="gemma4:26b")
            p.add_argument("--num-predict", type=int, default=24)
            p.add_argument("--out", required=True)
        if name == "validate":
            p.add_argument("--reference", required=True)
            p.add_argument("--out", required=True)
        if name == "trace":
            p.add_argument("--tokens", required=True, help=".npz with seqs [S,T] and domains [S]")
            p.add_argument("--out", required=True)
            p.add_argument("--batch", type=int, default=8)
            p.add_argument("--lookahead", type=int, default=3)
            p.add_argument("--max-seqs", type=int, default=None)
            p.add_argument("--domains", default=None, help="comma-separated subset of domains to trace")
            p.add_argument("--expert-bits", type=int, default=0, help="A5 preview: fake-quantize cold experts to this many bits")
            p.add_argument("--quant-group", type=int, default=64)
            p.add_argument("--hot-trace", default=None, help="trace whose 'calib' domain defines the static hot set")
            p.add_argument("--hot-frac", type=float, default=0.2, help="share of experts per layer kept as shipped")
    args = ap.parse_args(argv)
    return {"selftest": cmd_selftest, "reference": cmd_reference, "validate": cmd_validate, "tokens": cmd_tokens,
            "trace": cmd_trace}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
